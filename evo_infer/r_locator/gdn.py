import math

import torch
import torch.nn.functional as F
from torch import nn

from ..ops.activation import silu_and_mul
from ..utils.feature_encoder import FeatureEncoder
from ..ops.gdn import (
  GDNContext, can_use_fused_gdn_decode, conv, fused_chunk_gdn,
  fused_gdn_decode,
)
from ..ops.norm import fused_add_rms_norm
from ..utils.mlp import GatedMLP
from ..utils.gdn import CONV_WIDTH, GDN

def session_bytes(params):
  cap = params.scheduler.max_seqs * params.runtime.max_tot_tokens
  # RSession stores X.
  return cap * params.spec.locator_dim * params.runtime.dtype.itemsize

class RSession:
  def __init__(self, model, prompt_ids, max_new_tokens):
    self.model  = model
    self.t      = 0
    self.last_q = None

    weight   = model.src_encoder.out_norm.weight
    capacity = len(prompt_ids) + max_new_tokens
    self.x   = weight.new_empty((capacity, weight.numel()))

class RLocator(nn.Module):
  def __init__(self, params):
    super().__init__()

    s, r = params.spec, params.r_locator
    d = s.locator_dim

    assert d % r.num_heads == 0

    self.params        = params
    self.src_encoder   = FeatureEncoder(params, d)
    self.query_encoder = FeatureEncoder(params, d)
    self.gdn           = GDN(d, r.num_heads)
    self.stop_head     = GatedMLP(2 * d, d, 1)

  def prepare(self):
    self.gdn.prepare()

  # hidden: 4 * list[(n, d_model)]
  def encode_src(self, hidden):
    return self.src_encoder(hidden)

  # hidden: 4 * list[(n, d_model)]
  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def _score(self, feat, q):
    return self.stop_head(
      torch.cat((feat, q.expand_as(feat)), dim=-1),
    ).squeeze(-1)

  @torch.no_grad()
  def locate(self, x, l, q):
    min_copy = self.params.spec.min_copy

    t = len(x)
    if t - l < min_copy:
      return l

    cfg    = self.params.r_locator
    # sigmoid 反函数
    thresh = math.log(cfg.stop_threshold / (1.0 - cfg.stop_threshold))
    src    = x[l : t]
    conv   = None
    recur  = None

    start = 0
    while start < len(src):
      width = cfg.scan_chunk - int(start == 0)
      end   = min(start + width, len(src))
      chunk = src[start : end]
      if start == 0:
        chunk = torch.cat((q, chunk), dim=0)
      feat, conv, recur = self.gdn.forward_seq(chunk, conv, recur)
      if start == 0:
        feat = feat[1 :]
      skip = max(0, min_copy - start)
      if skip < feat.size(0):
        hits = (self._score(feat[skip :], q).float() > thresh).nonzero()
        if hits.numel():
          return l + start + skip + hits[0].item()
      start = end
    return t

  @torch.no_grad()
  def locate_batch(
    self, sessions, starts, max_lens, return_stats=False, threshold=None,
  ):
    min_copy = self.params.spec.min_copy
    cfg = self.params.r_locator
    th = cfg.stop_threshold if threshold is None else threshold
    thresh = math.log(th / (1.0 - th))
    results = list(starts)
    out = results
    n_req = len(starts)
    if return_stats:
      cur_max = [float("-inf")] * n_req
      cur_sum = [0.0] * n_req
      cur_cnt = [0] * n_req
      r_max_out = [0.0] * n_req
      r_mean_out = [0.0] * n_req
      stops = [0.0] * n_req
      out = results, r_max_out, r_mean_out, stops
    active = []
    for req_i, (sess, l, ml) in enumerate(zip(sessions, starts, max_lens)):
      limit = sess.t if ml is None else min(sess.t, l + 1 + ml)
      if limit - l >= min_copy:
        active.append((req_i, sess, l, limit, len(active)))
    if not active:
      return out

    ref = active[0][1].x
    n_act = len(active)
    nh, hd = self.gdn.num_heads, self.gdn.head_dim
    d = ref.size(-1)
    conv_buf = ref.new_zeros((n_act, CONV_WIDTH, 3 * d))
    recur_buf = ref.new_zeros((n_act, nh, hd, hd), dtype=torch.float32)

    offset = 0
    while active:
      q_pad = int(offset == 0)
      width = cfg.scan_chunk - q_pad
      chunks, lens, sids = [], [], []
      sc_meta = []
      for req_i, sess, l, limit, sid in active:
        s0 = l + offset
        s1 = min(limit, s0 + width)
        ch = sess.x[s0:s1]
        if q_pad:
          ch = torch.cat((sess.last_q, ch), dim=0)
        chunks.append(ch)
        lens.append(ch.size(0))
        sids.append(sid)
        sc_meta.append((req_i, sess, l, limit, sid, s1, ch.size(0)))

      feat = _gdn_forward_batch(
        self.gdn, torch.cat(chunks, dim=0), lens, sids, conv_buf, recur_buf,
      )
      sc_f, sc_q, spans = [], [], []
      off, sc_off = 0, 0
      skip = max(0, min_copy - offset)
      for req_i, sess, l, limit, sid, s1, clen in sc_meta:
        f_len = clen - q_pad
        if skip < f_len:
          n_sc = f_len - skip
          sc_f.append(feat[off + q_pad + skip : off + clen])
          sc_q.append(sess.last_q.expand(n_sc, -1))
          spans.append((sc_off, sc_off + n_sc))
          sc_off += n_sc
        else:
          spans.append((0, 0))
        off += clen

      if sc_f:
        scores = self._score(torch.cat(sc_f, dim=0), torch.cat(sc_q, dim=0))
        first, stats = _score_wave_hits(
          scores, spans, len(sc_meta), thresh, return_stats,
        )
      else:
        first = [-1] * len(sc_meta)
        stats = None

      next_active = []
      for idx, ((req_i, sess, l, limit, sid, s1, _), pos) in enumerate(
        zip(sc_meta, first),
      ):
        if return_stats and stats is not None:
          _, w_cnt, w_sum, w_max, stop_val = stats[idx]
          if w_cnt > 0:
            if w_max > cur_max[req_i]:
              cur_max[req_i] = w_max
            cur_sum[req_i] += w_sum
            cur_cnt[req_i] += int(w_cnt)
        if pos >= 0:
          results[req_i] = l + offset + skip + pos
          if return_stats:
            stops[req_i] = stop_val
            if cur_cnt[req_i] > 0:
              r_max_out[req_i] = cur_max[req_i]
              r_mean_out[req_i] = cur_sum[req_i] / cur_cnt[req_i]
            else:
              r_max_out[req_i] = r_mean_out[req_i] = stop_val
          continue
        if s1 >= limit:
          results[req_i] = limit
          if return_stats and cur_cnt[req_i] > 0:
            r_max_out[req_i] = cur_max[req_i]
            r_mean_out[req_i] = cur_sum[req_i] / cur_cnt[req_i]
        else:
          next_active.append((req_i, sess, l, limit, sid))
      active = next_active
      offset += width
    return out

def _score_wave_hits(scores, spans, m, thresh, return_stats=False):
  lens_sc = [b - a for a, b in spans]
  max_n = max(lens_sc)
  dev = scores.device
  if min(lens_sc) == max_n:
    sc_mat = scores.float().view(m, max_n)
    valid = torch.ones((m, max_n), dtype=torch.bool, device=dev)
  else:
    lens_t = torch.tensor(lens_sc, dtype=torch.long, device=dev)
    starts_t = torch.tensor([a for a, _ in spans], dtype=torch.long, device=dev)
    row_ids = torch.repeat_interleave(
      torch.arange(m, device=dev), lens_t, output_size=scores.numel(),
    )
    col_ids = torch.arange(scores.numel(), device=dev)
    col_ids -= torch.repeat_interleave(
      starts_t, lens_t, output_size=scores.numel(),
    )
    sc_mat = torch.zeros((m, max_n), dtype=torch.float32, device=dev)
    valid = torch.zeros((m, max_n), dtype=torch.bool, device=dev)
    sc_mat[row_ids, col_ids] = scores.float()
    valid[row_ids, col_ids] = True

  mask = valid & (sc_mat > thresh)
  has_hit = mask.any(dim=1)
  first_t = torch.where(has_hit, mask.to(torch.int32).argmax(dim=1), -1)
  if not return_stats:
    return first_t.tolist(), None

  col_rng = torch.arange(max_n, device=dev)[None, :]
  inner = valid & torch.where(
    has_hit[:, None], col_rng < first_t[:, None], True,
  )
  w_cnt = inner.sum(dim=1)
  w_sum = torch.where(inner, sc_mat, 0.0).sum(dim=1)
  w_max = sc_mat.masked_fill(~inner, float("-inf")).max(dim=1).values
  stop_val = sc_mat[torch.arange(m, device=dev), first_t.clamp_min(0)]
  packed = torch.stack(
    (first_t.float(), w_cnt.float(), w_sum, w_max, stop_val), dim=1,
  ).tolist()
  return [int(row[0]) for row in packed], packed

def _gdn_forward_batch(gdn_mod, x, lens, ids, conv_buf, recur_buf):
  d = x.size(-1)
  nh, hd = gdn_mod.num_heads, gdn_mod.head_dim
  h = gdn_mod.norm(x)
  proj = F.linear(h, gdn_mod._in_w)
  qkv, z, a, b = (
    t.contiguous() for t in proj.split((3 * d, d, nh, nh), dim=-1)
  )
  gdn = GDNContext.build(lens, ids, z.device)
  qkv = conv(qkv, gdn_mod._conv_w, conv_buf, gdn)
  fn = fused_gdn_decode if can_use_fused_gdn_decode(gdn) else fused_chunk_gdn
  out = fn(
    qkv, z, a, b, gdn_mod.A_log, gdn_mod.dt_bias,
    gdn_mod.norm_gated.weight, recur_buf, gdn, nh, nh, gdn_mod.norm_gated.eps,
  )
  z_ffn, x = fused_add_rms_norm(
    gdn_mod.out_proj(out), x, gdn_mod.ffn.norm.weight, gdn_mod.ffn.norm.eps,
  )
  return x + gdn_mod.ffn.down(
    silu_and_mul(gdn_mod.ffn.gate(z_ffn), gdn_mod.ffn.up(z_ffn)),
  )

@torch.no_grad()
def commit_r_batch(model, sessions, hidden, spans, last_idx):
  x_all = model.encode_src(hidden)
  q_all = model.encode_query([h[last_idx] for h in hidden])
  for i, (sess, (s, e)) in enumerate(zip(sessions, spans)):
    start, end = sess.t, sess.t + e - s
    sess.x[start : end] = x_all[s : e]
    sess.t              = end
    sess.last_q         = q_all[i : i + 1]

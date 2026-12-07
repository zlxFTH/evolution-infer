import math

import torch
from torch import nn
import torch.nn.functional as F

from ..model.mlp import GatedMLP
from ..model.norm import RMSNorm
from ..ops.rope import apply_interleaved_rope
from .encoder import MIN_COPY, FeatureEncoder, Anchors
from .hazard import (
  DEFAULT_MAX_SCAN, EARLY_STOP_EPS, MAX_TRAIN_LEN, SCAN_CHUNK,
  HazardRSession, build_causal_batch, chunk_survival, hazard_loss,
  hazard_predict, slice_source,
)

class CausalAttnBlock(nn.Module):
  def __init__(self, d, n_heads):
    super().__init__()
    self.n_heads = n_heads
    self.head_dim = d // n_heads
    self.norm = RMSNorm(d)
    self.q_proj = nn.Linear(d, d, bias=False)
    self.k_proj = nn.Linear(d, d, bias=False)
    self.v_proj = nn.Linear(d, d, bias=False)
    self.o_proj = nn.Linear(d, d, bias=False)
    self.ffn = GatedMLP(d, d * 2, d)

  def forward(self, states, *, kv_cache=None, start_pos=0):
    b, s, d = states.shape
    h, hd = self.n_heads, self.head_dim
    x = self.norm(states)
    pos = torch.arange(start_pos, start_pos + s, device=states.device)
    pos = pos[None, :, None]
    q = apply_interleaved_rope(self.q_proj(x).view(b, s, h, hd), pos)
    k = apply_interleaved_rope(self.k_proj(x).view(b, s, h, hd), pos)
    v = self.v_proj(x).view(b, s, h, hd)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if kv_cache is None:
      out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
      new_cache = (k, v)
    else:
      k_prev, v_prev = kv_cache
      k_all = torch.cat((k_prev, k), dim=2)
      v_all = torch.cat((v_prev, v), dim=2)
      prev_len = k_prev.size(2)
      rows = torch.arange(s, device=states.device)[:, None]
      cols = torch.arange(prev_len + s, device=states.device)[None, :]
      out = F.scaled_dot_product_attention(
        q, k_all, v_all, attn_mask=(cols <= prev_len + rows)[None, None],
      )
      new_cache = (k_all, v_all)
    out = out.transpose(1, 2).reshape(b, s, d)
    states = states + self.o_proj(out)
    return states + self.ffn(states), new_cache

class CausalAttnRLocator(FeatureEncoder):
  use_query_encoder = True
  anchor_batch_size = 16
  end_cost_ratio = 0.0023

  def __init__(
    self, d_model=5120, d=512, min_copy=MIN_COPY, max_scan=DEFAULT_MAX_SCAN,
    max_train_len=MAX_TRAIN_LEN, scan_chunk=SCAN_CHUNK,
    early_stop_eps=EARLY_STOP_EPS, n_heads=8,
  ):
    super().__init__(d_model, d)
    while n_heads > 1 and (d % n_heads or (d // n_heads) % 2):
      n_heads //= 2
    assert max_scan >= min_copy
    self.d = d
    self.n_heads = n_heads
    self.min_copy = min_copy
    self.max_scan = max_scan
    self.max_train_len = max_train_len
    self.scan_chunk = scan_chunk
    self.early_stop_eps = early_stop_eps
    self.query_encoder = FeatureEncoder(d_model, d)
    self.x_eos = nn.Parameter(torch.zeros(d))
    self.block = CausalAttnBlock(d, n_heads)
    self.stop_head = GatedMLP(2 * d, d, 1)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def prepare_eval(self, x):
    return None

  def new_session(self, prompt_ids, max_new_tokens):
    return HazardRSession(self, prompt_ids, max_new_tokens)

  def forward_logits(self, x, visible, left, m, *, q=None):
    if not len(visible):
      return x.new_empty((0, 0))
    q = x[visible - 1] if q is None else q
    states = build_causal_batch(x, visible, left, m, q, self.x_eos)
    out, _ = self.block(states)
    s_tok = out[:, 1:]
    q_exp = q.to(s_tok.dtype)[:, None].expand_as(s_tok)
    return self.stop_head(torch.cat((s_tok, q_exp), dim=-1)).squeeze(-1)

  def loss(self, x, anchors, *, q=None):
    batch = Anchors(x, anchors)
    visible, left, right = batch.ends()
    if not len(left):
      return {"end": x.new_zeros(())}
    if q is not None and len(q) == len(batch.positive):
      if not batch.positive.all():
        q = q[batch.positive]
    m = (right - left).clamp_max(self.max_train_len)
    logits = self.forward_logits(x, visible, left, m, q=q)
    return {"end": hazard_loss(logits, visible, left, right, self.min_copy, m)}

  def predict_end(
    self, x, visible, left, *, cache=None, q=None, max_scan=None,
  ):
    if not len(visible):
      return x.new_empty((0,), dtype=torch.long)
    cap = self.max_scan if max_scan is None else max_scan
    m = (visible - left).clamp_max(cap)
    logits = self.forward_logits(x, visible, left, m, q=q)
    return hazard_predict(logits, left, m, self.min_copy, self.end_cost_ratio)

  @torch.no_grad()
  def locate(self, x, left, *, cache=None, q=None, max_scan=None):
    v = len(x)
    cap = self.max_scan if max_scan is None else max_scan
    m = min(v - left, cap)
    q_vec = x[v - 1 : v] if q is None else q.reshape(1, -1).to(x.dtype)
    src = slice_source(x, v, left, m, self.x_eos)
    logits, kv, log_surv, start = [], None, 0.0, 0
    limit = math.log(self.early_stop_eps) if self.early_stop_eps > 0 else 0.0
    while start < len(src):
      end = min(start + self.scan_chunk, len(src))
      block = src[start:end][None]
      if start == 0:
        block = torch.cat((q_vec[None], block), dim=1)
      out, kv = self.block(
        block, kv_cache=kv, start_pos=start + 1 if start else 0,
      )
      feat = out[:, 1:] if start == 0 else out
      q_exp = q_vec.to(feat.dtype)[None].expand_as(feat)
      scores = self.stop_head(torch.cat((feat, q_exp), dim=-1)).squeeze(-1)
      logits.append(scores)
      log_surv += chunk_survival(scores, start, self.min_copy)
      start = end
      if (start > self.min_copy and self.early_stop_eps > 0
          and log_surv < limit):
        break
    scanned = x.new_tensor([start - 1], dtype=torch.long)
    left_t = x.new_tensor([left], dtype=torch.long)
    return hazard_predict(
      torch.cat(logits, dim=1), left_t, scanned, self.min_copy,
      self.end_cost_ratio,
    ).item()

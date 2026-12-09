import math

import torch
import torch.nn.functional as F
from torch import nn

from ..utils.attn_block import CachedAttnBlock, SelfAttnBlock
from ..utils.encoder import FeatureEncoder
from ..utils.gdn import GDN
from ..dspark import DraftState, DSparkModel
from ..utils.mlp import GatedMLP
from ..utils.norm import RMS_NORM_EPS, RMSNorm
from ..ops.rope import ROPE_BASE, apply_interleaved_rope

MixDraft = DSparkModel

class MixStart(nn.Module):
  def __init__(self, params):
    super().__init__()
    s, ds, mx = params.spec, params.dspark, params.mix
    d = ds.draft_dim
    n_heads = ds.num_heads
    while n_heads > 1 and (d % n_heads or (d // n_heads) % 2):
      n_heads //= 2
    self.min_copy = s.min_copy
    self.src_encoder = FeatureEncoder(params, d)
    self.query_encoder = FeatureEncoder(params, d)
    self.d = d
    self.n_heads = n_heads
    self.coarse_window = mx.coarse_window
    self.right_window = mx.right_window
    self.top_m = mx.top_m
    self.qkv_norm = RMSNorm(d, RMS_NORM_EPS)
    self.q_proj = nn.Linear(d, d, bias=False)
    self.k_proj = nn.Linear(d, d, bias=False)
    self.v_proj = nn.Linear(d, d, bias=False)
    self.cand_init = nn.Sequential(
      RMSNorm(d + 1, RMS_NORM_EPS), nn.Linear(d + 1, d, bias=False),
    )
    self.coarse_block1 = CachedAttnBlock(d, n_heads)
    self.coarse_block2 = SelfAttnBlock(d, n_heads)
    self.coarse_head = GatedMLP(d, d, 1)
    self.fine_block1 = CachedAttnBlock(d, n_heads)
    self.fine_block2 = SelfAttnBlock(d, n_heads)
    self.fine_head = GatedMLP(d, d, 1)

  def encode_src(self, hidden):
    return self.src_encoder(hidden)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def project_qkv(self, x, start_pos):
    h = self.qkv_norm(x)
    hd = self.d // self.n_heads
    q = self.q_proj(h).view(-1, self.n_heads, hd)
    k = self.k_proj(h).view(-1, self.n_heads, hd)
    v = self.v_proj(h).view(-1, self.n_heads, hd)
    pos = torch.arange(start_pos, start_pos + x.size(0), device=x.device)
    return (
      apply_interleaved_rope(q, pos[:, None], ROPE_BASE),
      apply_interleaved_rope(k, pos[:, None], ROPE_BASE), v,
    )

  def _window(self, x, q_rot, k_rot, v, safe, t, window, valid):
    b, m = safe.shape
    offs = torch.arange(window, device=x.device)
    win_pos = safe[:, :, None] + offs[None, None, :]
    win_valid = valid[:, :, None] & (win_pos < t[:, None, None])
    win_safe = win_pos.minimum(t[:, None, None] - 1)
    mask = torch.cat(
      (torch.ones((b, m, 1), dtype=torch.bool, device=x.device), win_valid),
      dim=2,
    ).reshape(b * m, 1, 1, window + 1)
    return (
      x[win_safe],
      q_rot[win_safe].permute(0, 1, 3, 2, 4),
      k_rot[win_safe].permute(0, 1, 3, 2, 4),
      v[win_safe].permute(0, 1, 3, 2, 4),
      mask,
    )

  @torch.inference_mode()
  def locate_topk(self, x, candidates, *, qkv, q, top_r, threshold):
    if not candidates:
      return 0.0, []
    t = len(x)
    t_vec = x.new_tensor([t], dtype=torch.long)
    positions, overlaps = x.new_tensor(candidates, dtype=torch.long).T
    pos = positions[None]
    valid = (pos >= 0) & (pos <= t - self.min_copy)
    safe = pos.clamp_min(0).minimum(t_vec[:, None] - 1)
    q_rot, k_rot, v = qkv
    suffix = overlaps[None].to(x.dtype).log1p()[..., None]
    k = len(candidates)
    virt = self.cand_init(torch.cat((q[:, None].expand(-1, k, -1), suffix), -1))
    xw, qw, kw, vw, cmask = self._window(
      x, q_rot, k_rot, v, safe, t_vec, self.coarse_window, valid,
    )
    c_states = self.coarse_block1(virt, safe, xw, qw, kw, vw, cmask)
    c_states = self.coarse_block2(c_states, cmask)
    coarse = self.coarse_head(c_states[:, :, 0]).squeeze(-1).masked_fill(
      ~valid, -torch.inf,
    )
    if float(coarse[0].sigmoid().max().item()) < threshold:
      return 0.0, []
    top_idx = coarse.topk(min(self.top_m, k), dim=1).indices
    top_valid = valid.gather(1, top_idx)
    top_safe = safe.gather(1, top_idx)
    top_virt = virt.gather(1, top_idx[:, :, None].expand(-1, -1, self.d))
    xw, qw, kw, vw, fmask = self._window(
      x, q_rot, k_rot, v, top_safe, t_vec, self.right_window, top_valid,
    )
    f_states = self.fine_block1(top_virt, top_safe, xw, qw, kw, vw, fmask)
    f_states = self.fine_block2(f_states, fmask)
    scores = self.fine_head(f_states[:, :, 0]).squeeze(-1).masked_fill(
      ~top_valid, -torch.inf,
    )
    fine_vals, fine_pos = scores[0].topk(min(top_r, scores.size(1)))
    p_copy = float(fine_vals[0].sigmoid().item())
    if p_copy < threshold:
      return 0.0, []
    out = []
    top_indices = top_idx[0, fine_pos].tolist()
    for val, idx in zip(fine_vals.tolist(), top_indices):
      if math.isfinite(val):
        out.append((candidates[idx][0], val))
    return p_copy, out

def chunk_survival(scores, start, min_copy):
  skip = max(0, min_copy - start)
  if skip >= scores.numel():
    return 0.0
  return F.logsigmoid(-scores[skip:].float()).sum().item()

class MixEnd(nn.Module):
  def __init__(self, params):
    super().__init__()
    d = params.dspark.draft_dim
    n_heads = GDN.N_HEADS
    while n_heads > 1 and d % n_heads:
      n_heads //= 2
    self.src_encoder = FeatureEncoder(params, d)
    self.query_encoder = FeatureEncoder(params, d)
    self.gdn = GDN(d, n_heads)
    self.stop_head = GatedMLP(2 * d, d, 1)

  def encode_src(self, hidden):
    return self.src_encoder(hidden)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  @torch.inference_mode()
  def locate_utility(
    self, x, l, *, q, p_copy, agree, params, max_draft_len,
  ):
    s, mx = params.spec, params.mix
    t = len(x)
    span_cap = min(t - l, max_draft_len + 1)
    if span_cap < s.min_copy:
      return 0, -math.inf
    src = x[l : l + span_cap]
    _, conv, recur = self.gdn.forward_seq(q, None, None)
    logits, log_surv, start = [], 0.0, 0
    while start < len(src):
      end = min(start + mx.scan_chunk, len(src))
      feat, conv, recur = self.gdn.forward_seq(src[start:end], conv, recur)
      scores = self.stop_head(
        torch.cat((feat, q.expand_as(feat)), dim=-1),
      ).squeeze(-1)
      logits.append(scores)
      log_surv += chunk_survival(scores, start, s.min_copy)
      start = end
      scanned = start - 1
      if start > s.min_copy and scanned > 0:
        tail = 1.0 if agree is None else float(agree[scanned - 1])
        if tail < mx.branch_threshold:
          break
        if (
          mx.early_stop_eps > 0
          and p_copy * math.exp(log_surv) * tail < mx.early_stop_eps
        ):
          break
    n_extra = start - 1
    if n_extra < s.min_copy - 1:
      return 0, -math.inf
    all_logits = torch.cat(logits, dim=0).float()
    offs = torch.arange(all_logits.numel(), device=x.device)
    cont = F.logsigmoid(-all_logits).masked_fill(offs < s.min_copy, 0.0)
    r_surv = cont.cumsum(0)[1:n_extra + 1].exp()
    ag = (
      torch.ones(n_extra, device=x.device, dtype=torch.float32)
      if agree is None
      else agree[:n_extra].to(device=x.device, dtype=torch.float32)
    )
    tok_surv = p_copy * r_surv * ag
    d_idx = torch.arange(1, n_extra + 1, device=x.device)
    branch_ok = (ag >= mx.branch_threshold).cumprod(0).bool()
    valid = (d_idx >= s.min_copy - 1) & branch_ok
    exp_emitted = 1.0 + tok_surv.cumsum(0)
    cost = (
      1.0 + mx.end_cost_ratio * d_idx.float()
      + mx.replay_cost * (1.0 - tok_surv)
    )
    utility = (exp_emitted / cost).masked_fill(~valid, -math.inf)
    best_idx = int(utility.argmax().item())
    best_util = float(utility[best_idx].item())
    if not math.isfinite(best_util):
      return 0, -math.inf
    return best_idx + 1, best_util

class Mix(nn.Module):
  def __init__(self, params):
    super().__init__()
    self.params = params
    self.draft = DSparkModel(self.params)
    self.start = MixStart(self.params)
    self.end = MixEnd(self.params)

  def load_components(self, dspark, start, end):
    pairs = ((self.draft, dspark), (self.start, start), (self.end, end))
    for mod, src in pairs:
      if src is not None:
        state = src.state_dict() if isinstance(src, nn.Module) else src
        mod.load_state_dict(state)
    return self

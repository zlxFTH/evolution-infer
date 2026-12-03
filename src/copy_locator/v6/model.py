import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import MIN_COPY, CandidateStart, FeatureEncoder, GatedMLP
from ..common import TwoStageLocator, start_with_no_copy
from ..v3.model import PreProjectedMLP
from .session import Session

RIGHT_WINDOW = 512
TOP_M = 16
D_ATTN = 256
N_HEADS = 4
ROPE_BASE = 1000.0
EARLY_EXIT_PROB = 0.99

def apply_rope(x, positions, base=ROPE_BASE):
  half = x.size(-1) // 2
  freq = torch.arange(half, device=x.device, dtype=torch.float32) / half
  ang = positions.to(torch.float32)[..., None] / (base ** freq)
  cos, sin = ang.cos(), ang.sin()
  x0, x1 = x[..., 0::2].float(), x[..., 1::2].float()
  out = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
  return out.flatten(-2).to(x.dtype)

class SwiGLU(nn.Module):
  def __init__(self, dim, hidden_dim):
    super().__init__()
    self.norm = nn.RMSNorm(dim)
    self.gate = nn.Linear(dim, hidden_dim, bias=False)
    self.up = nn.Linear(dim, hidden_dim, bias=False)
    self.down = nn.Linear(hidden_dim, dim, bias=False)

  def forward(self, x):
    h = self.norm(x)
    return self.down(F.silu(self.gate(h)) * self.up(h))

class CrossAttnBlock(nn.Module):
  def __init__(self, d_attn=D_ATTN, n_heads=N_HEADS):
    super().__init__()
    self.n_heads = n_heads
    self.head_dim = d_attn // n_heads
    self.q_norm = nn.RMSNorm(d_attn)
    self.q_proj = nn.Linear(d_attn, d_attn, bias=False)
    self.o_proj = nn.Linear(d_attn, d_attn, bias=False)
    self.ffn = SwiGLU(d_attn, d_attn * 2)

  def forward(self, u, positions, k_win, v_win, win_mask):
    b, m, _ = u.shape
    w = k_win.size(3)
    q = self.q_proj(self.q_norm(u)).view(b, m, self.n_heads, self.head_dim)
    q = apply_rope(q, positions[:, :, None]).reshape(
      b * m, self.n_heads, 1, self.head_dim,
    )
    k = k_win.reshape(b * m, self.n_heads, w, self.head_dim)
    v = v_win.reshape(b * m, self.n_heads, w, self.head_dim)
    safe_mask = win_mask.clone()
    safe_mask[:, :, 0] = True
    mask = safe_mask.reshape(b * m, 1, 1, w)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    u = u + self.o_proj(out.reshape(b, m, -1))
    return u + self.ffn(u)

class CopyLocator(CandidateStart, TwoStageLocator):
  start_threshold = 0.5
  end_cost_ratio = 0.0023

  def __init__(
    self, d_model=5120, d=512, d_span=None, min_copy=MIN_COPY,
    right_window=RIGHT_WINDOW, top_m=TOP_M, d_attn=D_ATTN,
    n_heads=N_HEADS, early_exit_prob=EARLY_EXIT_PROB,
  ):
    super().__init__(d_model, d, None, min_copy)
    self.query_encoder = FeatureEncoder(d_model, d)
    self.right_window = right_window
    self.top_m = top_m
    self.d_attn = d_attn
    self.n_heads = n_heads
    self.early_exit_prob = early_exit_prob
    self.mlp_start = PreProjectedMLP(d, 512, cand_dim=d)
    self.mlp_no_copy = GatedMLP(d + 2, 256)
    self.kv_norm = nn.RMSNorm(d)
    self.k_proj = nn.Linear(d, d_attn, bias=False)
    self.v_proj = nn.Linear(d, d_attn, bias=False)
    self.cand_init = nn.Sequential(
      nn.RMSNorm(2 * d + 1), nn.Linear(2 * d + 1, d_attn, bias=False),
    )
    self.blocks = nn.ModuleList(
      [CrossAttnBlock(d_attn, n_heads) for _ in range(2)],
    )
    self.fine_head = GatedMLP(d_attn, d_attn)
    self.fine_no_copy = GatedMLP(d + 2, 256)

  def encode_query(self, hidden, seg_ids):
    return self.query_encoder(hidden, seg_ids)

  def project_kv(self, x, start_pos=0):
    h = self.kv_norm(x)
    head_dim = self.d_attn // self.n_heads
    k = self.k_proj(h).view(-1, self.n_heads, head_dim)
    v = self.v_proj(h).view(-1, self.n_heads, head_dim)
    pos = torch.arange(start_pos, start_pos + x.size(0), device=x.device)
    return apply_rope(k, pos[:, None]), v

  def new_session(
    self, prompt_ids, max_new_tokens, *, cot_end_ids=(), min_start_prob=None,
  ):
    return Session(
      self, prompt_ids, max_new_tokens, cot_end_ids,
      min_start_prob=min_start_prob,
    )

  def coarse_logits(
    self, x, visible, positions, overlaps, *, projected=None, q=None,
  ):
    q = x[visible - 1] if q is None else q
    valid = (positions >= 0) & (positions <= visible[:, None] - self.min_copy)
    suffix = overlaps.to(x.dtype).log1p()[..., None]
    if projected is None:
      safe = positions.clamp_min(0).minimum(visible[:, None] - 1)
      query = q[:, None].expand(-1, positions.size(1), -1)
      features = torch.cat((query, suffix, x[safe]), dim=-1)
      scores = self.mlp_start(features)
    else:
      scores = self.mlp_start.score_projected(q, suffix, *projected)
    return start_with_no_copy(self.mlp_no_copy, q, scores.squeeze(-1), valid)

  def fine_logits(
    self, x, visible, positions, overlaps, top_idx, *, kv=None, q=None,
  ):
    q = x[visible - 1] if q is None else q
    top_pos = positions.gather(1, top_idx)
    top_ov = overlaps.gather(1, top_idx)
    top_valid = (top_pos >= 0) & (top_pos <= visible[:, None] - self.min_copy)
    safe = top_pos.clamp_min(0).minimum(visible[:, None] - 1)
    k_rot, v = self.project_kv(x) if kv is None else kv
    offs = torch.arange(self.right_window, device=x.device)
    win_pos = safe[:, :, None] + offs[None, None, :]
    win_valid = top_valid[:, :, None] & (win_pos < visible[:, None, None])
    win_safe = win_pos.minimum(visible[:, None, None] - 1)
    k_win = k_rot[win_safe].permute(0, 1, 3, 2, 4)
    v_win = v[win_safe].permute(0, 1, 3, 2, 4)
    suffix = top_ov.to(x.dtype).log1p()[..., None]
    query = q[:, None].expand(-1, top_idx.size(1), -1)
    u = self.cand_init(torch.cat((query, x[safe], suffix), dim=-1))
    for block in self.blocks:
      u = block(u, safe, k_win, v_win, win_valid)
    scores = self.fine_head(u).squeeze(-1)
    return start_with_no_copy(self.fine_no_copy, q, scores, top_valid)

  def forward_start(
    self, x, visible, positions, overlaps, *, projected=None, kv=None,
    q=None, force_include=None,
  ):
    coarse = self.coarse_logits(
      x, visible, positions, overlaps, projected=projected, q=q,
    )
    k = positions.size(1)
    m = min(self.top_m, k)
    if m == 0:
      return coarse, coarse
    if (
      not self.training and force_include is None
      and self.early_exit_prob < 1.0 and visible.numel() == 1
      and coarse.softmax(-1)[0, 0] >= self.early_exit_prob
    ):
      return coarse, coarse
    _, top_idx = coarse[:, 1:].topk(m, dim=1)
    if force_include is not None:
      has_force = force_include >= 0
      present = (top_idx == force_include[:, None]).any(dim=1)
      replace = has_force & ~present
      if replace.any():
        top_idx = top_idx.clone()
        top_idx[replace, -1] = force_include[replace]
    fine = self.fine_logits(
      x, visible, positions, overlaps, top_idx, kv=kv, q=q,
    )
    full = fine.new_full((positions.size(0), k), -torch.inf)
    full.scatter_(1, top_idx, fine[:, 1:])
    return coarse, torch.cat((fine[:, :1], full), dim=1)

  def start_logits(
    self, x, visible, positions, overlaps, *, projected=None, kv=None,
    q=None, force_include=None,
  ):
    return self.forward_start(
      x, visible, positions, overlaps, projected=projected, kv=kv,
      q=q, force_include=force_include,
    )[1]

  def choose_start(self, logits, overlaps, *, min_start_prob=None):
    if min_start_prob is None:
      min_start_prob = self.start_threshold
    candidates = logits[1:]
    if not candidates.numel():
      return 0
    copy_prob = candidates.logsumexp(0).sub(logits[0]).sigmoid()
    should_copy = copy_prob >= min_start_prob
    pick = candidates.argmax() + 1
    return pick.masked_fill(~should_copy, 0).item()

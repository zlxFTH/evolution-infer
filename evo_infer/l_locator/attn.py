import torch
import torch.nn.functional as F
from torch import nn

from ..model.mlp import GatedMLP
from ..model.norm import RMSNorm
from ..ops.rope import apply_interleaved_rope
from .encoder import MIN_COPY, FeatureEncoder
from .index import StartIndex
from .training import Anchors, candidate_batch

COARSE_WINDOW = MIN_COPY
RIGHT_WINDOW = 512
TOP_M = 16
N_HEADS = 8

class CachedAttnBlock(nn.Module):
  def __init__(self, d, n_heads):
    super().__init__()
    self.n_heads = n_heads
    self.head_dim = d // n_heads
    self.virt_norm = RMSNorm(d)
    self.virt_q = nn.Linear(d, d, bias=False)
    self.virt_k = nn.Linear(d, d, bias=False)
    self.virt_v = nn.Linear(d, d, bias=False)
    self.o_proj = nn.Linear(d, d, bias=False)
    self.ffn = GatedMLP(d, d * 2, d)

  def forward(self, virt, positions, x_win, q_win, k_win, v_win, mask):
    b, m, w, d = x_win.shape
    h, hd = self.n_heads, self.head_dim
    vn = self.virt_norm(virt)
    v_pos = (positions - 1)[:, :, None]
    vq = apply_interleaved_rope(
      self.virt_q(vn).view(b, m, h, hd), v_pos,
    )[:, :, :, None, :]
    vk = apply_interleaved_rope(
      self.virt_k(vn).view(b, m, h, hd), v_pos,
    )[:, :, :, None, :]
    vv = self.virt_v(vn).view(b, m, h, 1, hd)
    q = torch.cat((vq, q_win), dim=3).reshape(b * m, h, w + 1, hd)
    k = torch.cat((vk, k_win), dim=3).reshape(b * m, h, w + 1, hd)
    v = torch.cat((vv, v_win), dim=3).reshape(b * m, h, w + 1, hd)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    states = torch.cat((virt[:, :, None, :], x_win), dim=2)
    states = states + self.o_proj(out.transpose(1, 2).reshape(b, m, w + 1, d))
    return states + self.ffn(states)

class SelfAttnBlock(nn.Module):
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

  def forward(self, states, mask):
    b, m, seq, d = states.shape
    h, hd = self.n_heads, self.head_dim
    s = self.norm(states)
    pos = torch.arange(seq, device=states.device)[None, None, :, None]
    q = apply_interleaved_rope(self.q_proj(s).view(b, m, seq, h, hd), pos)
    k = apply_interleaved_rope(self.k_proj(s).view(b, m, seq, h, hd), pos)
    v = self.v_proj(s).view(b, m, seq, h, hd)
    q = q.permute(0, 1, 3, 2, 4).reshape(b * m, h, seq, hd)
    k = k.permute(0, 1, 3, 2, 4).reshape(b * m, h, seq, hd)
    v = v.permute(0, 1, 3, 2, 4).reshape(b * m, h, seq, hd)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    states = states + self.o_proj(out.transpose(1, 2).reshape(b, m, seq, d))
    return states + self.ffn(states)

class AttnLLocator(FeatureEncoder):
  start_threshold = 0.5
  anchor_batch_size = 8
  use_query_encoder = True

  def __init__(
    self, d_model=5120, d=512, min_copy=MIN_COPY,
    coarse_window=COARSE_WINDOW, right_window=RIGHT_WINDOW, top_m=TOP_M,
    n_heads=N_HEADS,
  ):
    super().__init__(d_model, d)
    while n_heads > 1 and (d % n_heads or (d // n_heads) % 2):
      n_heads //= 2
    self.min_copy = min_copy
    self.query_encoder = FeatureEncoder(d_model, d)
    self.d = d
    self.n_heads = n_heads
    self.coarse_window = coarse_window
    self.right_window = right_window
    self.top_m = top_m
    self.qkv_norm = RMSNorm(d)
    self.q_proj = nn.Linear(d, d, bias=False)
    self.k_proj = nn.Linear(d, d, bias=False)
    self.v_proj = nn.Linear(d, d, bias=False)
    self.cand_init = nn.Sequential(
      RMSNorm(d + 1), nn.Linear(d + 1, d, bias=False),
    )
    self.coarse_block1 = CachedAttnBlock(d, n_heads)
    self.coarse_block2 = SelfAttnBlock(d, n_heads)
    self.coarse_head = GatedMLP(d, d, 1)
    self.fine_block1 = CachedAttnBlock(d, n_heads)
    self.fine_block2 = SelfAttnBlock(d, n_heads)
    self.fine_head = GatedMLP(d, d, 1)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def project_qkv(self, x, start_pos=0):
    h = self.qkv_norm(x)
    hd = self.d // self.n_heads
    q = self.q_proj(h).view(-1, self.n_heads, hd)
    k = self.k_proj(h).view(-1, self.n_heads, hd)
    v = self.v_proj(h).view(-1, self.n_heads, hd)
    pos = torch.arange(start_pos, start_pos + x.size(0), device=x.device)
    return (
      apply_interleaved_rope(q, pos[:, None]),
      apply_interleaved_rope(k, pos[:, None]), v,
    )

  def prepare_eval(self, x):
    return self.project_qkv(x)

  def new_session(
    self, prompt_ids, max_new_tokens, *, min_start_prob=None,
  ):
    return LSession(
      self, prompt_ids, max_new_tokens,
      min_start_prob=min_start_prob,
    )

  def _window(self, x, q_rot, k_rot, v, safe, visible, window, valid):
    b, m = safe.shape
    offs = torch.arange(window, device=x.device)
    win_pos = safe[:, :, None] + offs[None, None, :]
    win_valid = valid[:, :, None] & (win_pos < visible[:, None, None])
    win_safe = win_pos.minimum(visible[:, None, None] - 1)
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

  def _coarse(self, x, visible, positions, overlaps, *, qkv=None, q=None):
    q = x[visible - 1] if q is None else q
    valid = (positions >= 0) & (positions <= visible[:, None] - self.min_copy)
    safe = positions.clamp_min(0).minimum(visible[:, None] - 1)
    q_rot, k_rot, v = self.project_qkv(x) if qkv is None else qkv
    suffix = overlaps.to(x.dtype).log1p()[..., None]
    k = positions.size(1)
    virt = self.cand_init(torch.cat((q[:, None].expand(-1, k, -1), suffix), -1))
    xw, qw, kw, vw, cmask = self._window(
      x, q_rot, k_rot, v, safe, visible, self.coarse_window, valid,
    )
    c_states = self.coarse_block1(virt, safe, xw, qw, kw, vw, cmask)
    c_states = self.coarse_block2(c_states, cmask)
    coarse = self.coarse_head(c_states[:, :, 0]).squeeze(-1).masked_fill(
      ~valid, -torch.inf,
    )
    return coarse, valid, safe, virt, q_rot, k_rot, v

  def _fine(
    self, x, visible, top_idx, valid, safe, virt, q_rot, k_rot, v, k,
  ):
    top_valid = valid.gather(1, top_idx)
    top_safe = safe.gather(1, top_idx)
    top_virt = virt.gather(1, top_idx[:, :, None].expand(-1, -1, self.d))
    xw, qw, kw, vw, fmask = self._window(
      x, q_rot, k_rot, v, top_safe, visible, self.right_window, top_valid,
    )
    f_states = self.fine_block1(top_virt, top_safe, xw, qw, kw, vw, fmask)
    f_states = self.fine_block2(f_states, fmask)
    scores = self.fine_head(f_states[:, :, 0]).squeeze(-1).masked_fill(
      ~top_valid, -torch.inf,
    )
    fine = scores.new_full((valid.size(0), k), -torch.inf)
    return fine.scatter(1, top_idx, scores)

  def forward_start(
    self, x, visible, positions, overlaps, *, qkv=None, q=None,
    force_include=None,
  ):
    k = positions.size(1)
    if k == 0:
      empty = x.new_empty((positions.size(0), 0))
      return empty, empty
    coarse, valid, safe, virt, q_rot, k_rot, v = self._coarse(
      x, visible, positions, overlaps, qkv=qkv, q=q,
    )
    _, top_idx = coarse.topk(min(self.top_m, k), dim=1)
    if force_include is not None:
      has_force = force_include >= 0
      present = (top_idx == force_include[:, None]).any(dim=1)
      replace = has_force & ~present
      if replace.any():
        top_idx = top_idx.clone()
        top_idx[replace, -1] = force_include[replace]
    fine = self._fine(
      x, visible, top_idx, valid, safe, virt, q_rot, k_rot, v, k,
    )
    return coarse, fine

  def choose_start(self, logits, overlaps, *, min_start_prob=None):
    lim = self.start_threshold if min_start_prob is None else min_start_prob
    if not logits.numel():
      return 0
    prob, pick = logits.sigmoid().max(0)
    return (pick + 1).masked_fill(prob < lim, 0).item()

  @torch.no_grad()
  def locate(
    self, x, candidates, *, qkv=None, q=None, cache=None, min_start_prob=None,
  ):
    if not candidates:
      return None
    if qkv is None and cache is not None:
      v = len(x)
      qkv = tuple(p[:v] for p in cache)
    visible = x.new_tensor([len(x)], dtype=torch.long)
    positions, overlaps = x.new_tensor(candidates, dtype=torch.long).T
    coarse, valid, safe, virt, q_rot, k_rot, v = self._coarse(
      x, visible, positions[None], overlaps[None], qkv=qkv, q=q,
    )
    ok = self.choose_start(coarse[0], overlaps, min_start_prob=min_start_prob)
    if not ok:
      return None
    k = len(candidates)
    top_idx = coarse.topk(min(self.top_m, k), dim=1).indices
    fine = self._fine(
      x, visible, top_idx, valid, safe, virt, q_rot, k_rot, v, k,
    )
    idx = fine[0].argmax().item()
    return candidates[idx][0]

  def loss(self, x, tokens, prompt_len, anchors, *, q=None, candidates=None):
    batch = Anchors(x, anchors)
    if candidates is None:
      candidates = candidate_batch(
        x, tokens, prompt_len, anchors, self.min_copy,
      )
    positions, overlaps, lengths = candidates
    valid = (
      (positions >= 0)
      & (positions <= batch.visible[:, None] - self.min_copy)
    )
    matches = lengths == (batch.right - batch.left)[:, None]
    pos_cands = matches & batch.positive[:, None]
    has_match = pos_cands.any(1)
    force = torch.where(has_match, pos_cands.to(torch.long).argmax(1), -1)
    coarse, fine = self.forward_start(
      x, batch.visible, positions, overlaps, q=q, force_include=force,
    )
    coarse_valid = valid & (~batch.positive[:, None] | has_match[:, None])
    fine_valid = coarse_valid & torch.isfinite(fine)
    return {
      "coarse": _balanced_bce(
        coarse, pos_cands, coarse_valid, batch.positive,
      ),
      "start": _balanced_bce(fine, pos_cands, fine_valid, batch.positive),
    }

class LSession:
  def __init__(
    self, model, prompt_ids, max_new_tokens, *, min_start_prob=None,
  ):
    self.model = model
    self.prompt_len = len(prompt_ids)
    self.visible = 0
    weight = model.out_norm.weight
    capacity = self.prompt_len + max_new_tokens
    self.x = weight.new_empty((capacity, weight.numel()))
    shape = (capacity, model.n_heads, model.d // model.n_heads)
    self.q_rot = self.x.new_empty(shape)
    self.k_rot = self.x.new_empty(shape)
    self.v = self.x.new_empty(shape)
    self.last_q = None
    ids = prompt_ids.tolist() if torch.is_tensor(prompt_ids) else prompt_ids
    self.index = StartIndex(ids, model.min_copy)
    self.min_start_prob = min_start_prob

  @torch.no_grad()
  def commit(self, ids, hidden):
    if not len(ids):
      return
    start = self.visible
    end = start + len(ids)
    x = self.model(hidden)
    q = self.model.encode_query([h[-1:] for h in hidden])
    q_rot, k_rot, v = self.model.project_qkv(x, start_pos=start)
    self.x[start:end] = x
    self.q_rot[start:end] = q_rot
    self.k_rot[start:end] = k_rot
    self.v[start:end] = v
    n_prompt = max(0, min(len(ids), self.prompt_len - start))
    generated = ids[n_prompt:]
    if torch.is_tensor(generated):
      generated = generated.tolist()
    self.index.extend(generated)
    self.visible = end
    self.last_q = q[-1:]

  @torch.no_grad()
  def locate(self, next_id):
    candidates = self.index.candidates(next_id)
    if not candidates:
      return None
    v = self.visible
    qkv = (self.q_rot[:v], self.k_rot[:v], self.v[:v])
    return self.model.locate(
      self.x[:v], candidates, qkv=qkv, q=self.last_q,
      min_start_prob=self.min_start_prob,
    )

def _balanced_bce(logits, pos_mask, valid_mask, is_pos):
  losses = []
  for b in range(logits.size(0)):
    v = valid_mask[b]
    if not v.any():
      continue
    s = logits[b, v]
    if is_pos[b]:
      p = pos_mask[b, v]
      if p.any():
        losses.append(F.binary_cross_entropy_with_logits(
          s[p], torch.ones_like(s[p]),
        ))
      if (~p).any():
        neg = s[~p]
        if neg.numel() > 16:
          neg = neg.topk(16).values
        losses.append(F.binary_cross_entropy_with_logits(
          neg, torch.zeros_like(neg),
        ))
    else:
      hard = s.topk(min(16, s.numel())).values
      losses.append(F.binary_cross_entropy_with_logits(
        hard, torch.zeros_like(hard),
      ))
  return torch.stack(losses).sum() if losses else logits.new_zeros(())

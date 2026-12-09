import torch
import torch.nn.functional as F
from torch import nn

from ..utils.attn_block import CachedAttnBlock, SelfAttnBlock
from ..utils.mlp import GatedMLP
from ..utils.norm import RMS_NORM_EPS, RMSNorm
from ..ops.rope import ROPE_BASE, apply_interleaved_rope
from ..params import Model, Params
from .encoder import MIN_COPY, FeatureEncoder
from .index import StartIndex
from .training import Labels, candidate_batch

COARSE_WINDOW = MIN_COPY
RIGHT_WINDOW = 512
TOP_M = 16
N_HEADS = 8

class AttnLLocator(nn.Module):
  start_threshold = 0.5
  label_batch_size = 8

  def __init__(
    self, d_model, d, min_copy, coarse_window, right_window, top_m, n_heads,
  ):
    super().__init__()
    while n_heads > 1 and (d % n_heads or (d // n_heads) % 2):
      n_heads //= 2
    self.min_copy = min_copy
    p = Params(model=Model(hidden_size=d_model))
    self.src_encoder = FeatureEncoder(p, d)
    self.query_encoder = FeatureEncoder(p, d)
    self.d = d
    self.n_heads = n_heads
    self.coarse_window = coarse_window
    self.right_window = right_window
    self.top_m = top_m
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

  def prepare_eval(self, x):
    return self.project_qkv(x, 0)

  def new_session(self, prompt_ids, max_new_tokens, min_start_prob):
    return LSession(self, prompt_ids, max_new_tokens, min_start_prob)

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

  def _coarse(self, x, t, positions, overlaps, qkv, q):
    valid = (positions >= 0) & (positions <= t[:, None] - self.min_copy)
    safe = positions.clamp_min(0).minimum(t[:, None] - 1)
    q_rot, k_rot, v = self.project_qkv(x, 0) if qkv is None else qkv
    suffix = overlaps.to(x.dtype).log1p()[..., None]
    k = positions.size(1)
    virt = self.cand_init(torch.cat((q[:, None].expand(-1, k, -1), suffix), -1))
    xw, qw, kw, vw, cmask = self._window(
      x, q_rot, k_rot, v, safe, t, self.coarse_window, valid,
    )
    c_states = self.coarse_block1(virt, safe, xw, qw, kw, vw, cmask)
    c_states = self.coarse_block2(c_states, cmask)
    coarse = self.coarse_head(c_states[:, :, 0]).squeeze(-1).masked_fill(
      ~valid, -torch.inf,
    )
    return coarse, valid, safe, virt, q_rot, k_rot, v

  def _fine(
    self, x, t, top_idx, valid, safe, virt, q_rot, k_rot, v, k,
  ):
    top_valid = valid.gather(1, top_idx)
    top_safe = safe.gather(1, top_idx)
    top_virt = virt.gather(1, top_idx[:, :, None].expand(-1, -1, self.d))
    xw, qw, kw, vw, fmask = self._window(
      x, q_rot, k_rot, v, top_safe, t, self.right_window, top_valid,
    )
    f_states = self.fine_block1(top_virt, top_safe, xw, qw, kw, vw, fmask)
    f_states = self.fine_block2(f_states, fmask)
    scores = self.fine_head(f_states[:, :, 0]).squeeze(-1).masked_fill(
      ~top_valid, -torch.inf,
    )
    fine = scores.new_full((valid.size(0), k), -torch.inf)
    return fine.scatter(1, top_idx, scores)

  def forward_start(
    self, x, t, positions, overlaps, qkv, q, force_include,
  ):
    k = positions.size(1)
    if k == 0:
      empty = x.new_empty((positions.size(0), 0))
      return empty, empty
    coarse, valid, safe, virt, q_rot, k_rot, v = self._coarse(
      x, t, positions, overlaps, qkv, q,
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
      x, t, top_idx, valid, safe, virt, q_rot, k_rot, v, k,
    )
    return coarse, fine

  def choose_start(self, logits, overlaps, min_start_prob):
    lim = self.start_threshold if min_start_prob is None else min_start_prob
    if not logits.numel():
      return 0
    prob, pick = logits.sigmoid().max(0)
    return (pick + 1).masked_fill(prob < lim, 0).item()

  @torch.no_grad()
  def locate(self, x, candidates, qkv, q, cache, min_start_prob):
    if not candidates:
      return None
    if qkv is None and cache is not None:
      t_len = len(x)
      qkv = tuple(p[:t_len] for p in cache)
    t = x.new_tensor([len(x)], dtype=torch.long)
    positions, overlaps = x.new_tensor(candidates, dtype=torch.long).T
    coarse, valid, safe, virt, q_rot, k_rot, v = self._coarse(
      x, t, positions[None], overlaps[None], qkv, q,
    )
    ok = self.choose_start(coarse[0], overlaps, min_start_prob)
    if not ok:
      return None
    k = len(candidates)
    top_idx = coarse.topk(min(self.top_m, k), dim=1).indices
    fine = self._fine(
      x, t, top_idx, valid, safe, virt, q_rot, k_rot, v, k,
    )
    idx = fine[0].argmax().item()
    return candidates[idx][0]

  def loss(self, x, tokens, prompt_len, labels, q, candidates):
    batch = Labels(x, labels)
    if candidates is None:
      candidates = candidate_batch(
        x, tokens, prompt_len, labels, self.min_copy,
      )
    positions, overlaps, lengths = candidates
    valid = (
      (positions >= 0)
      & (positions <= batch.t[:, None] - self.min_copy)
    )
    matches = lengths == (batch.r - batch.l)[:, None]
    pos_cands = matches & batch.positive[:, None]
    has_match = pos_cands.any(1)
    force = torch.where(has_match, pos_cands.to(torch.long).argmax(1), -1)
    coarse, fine = self.forward_start(
      x, batch.t, positions, overlaps, None, q, force,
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
  def __init__(self, model, prompt_ids, max_new_tokens, min_start_prob):
    self.model = model
    self.prompt_len = len(prompt_ids)
    self.t = 0
    weight = model.src_encoder.out_norm.weight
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
    start = self.t
    end = start + len(ids)
    x = self.model.encode_src(hidden)
    q = self.model.encode_query([h[-1:] for h in hidden])
    q_rot, k_rot, v = self.model.project_qkv(x, start)
    self.x[start:end] = x
    self.q_rot[start:end] = q_rot
    self.k_rot[start:end] = k_rot
    self.v[start:end] = v
    n_prompt = max(0, min(len(ids), self.prompt_len - start))
    generated = ids[n_prompt:]
    if torch.is_tensor(generated):
      generated = generated.tolist()
    self.index.extend(generated)
    self.t = end
    self.last_q = q[-1:]

  @torch.no_grad()
  def locate(self, next_id):
    candidates = self.index.candidates(next_id)
    if not candidates:
      return None
    t = self.t
    qkv = (self.q_rot[:t], self.k_rot[:t], self.v[:t])
    return self.model.locate(
      self.x[:t], candidates, qkv, self.last_q, None, self.min_start_prob,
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

L_BACKENDS = {"attn": AttnLLocator}
DEFAULT_L_BACKEND = "attn"
LLocator = AttnLLocator

def build_l_locator(backend, **kwargs):
  assert backend in L_BACKENDS
  return L_BACKENDS[backend](**kwargs)

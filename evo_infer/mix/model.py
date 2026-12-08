from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import nn

from ..common.blocks import (
  CachedAttnBlock, ConfidenceHead, DraftBlock, GDNBlock, LowRankMarkovHead,
  SelfAttnBlock,
)
from ..common.encoder import (
  HIDDEN_LAYERS, MIN_COPY, FeatureEncoder, HiddenFusion,
)
from ..common.hazard import chunk_survival, slice_source
from ..engine.sampling import sample_tokens
from ..model.mlp import GatedMLP
from ..model.norm import RMS_NORM_EPS, RMSNorm
from ..ops.rope import ROPE_BASE, apply_interleaved_rope

@dataclass(slots=True)
class MixConfig:
  block_size: int = 8
  num_draft_layers: int = 2
  hidden_size: int = 5120
  dim: int = 512
  num_heads: int = 8
  markov_rank: int = 256
  markov_type: str = "vanilla"
  vocab_size: int = 248320
  hidden_layers: tuple[int, ...] = HIDDEN_LAYERS
  min_copy: int = MIN_COPY
  coarse_window: int = MIN_COPY
  right_window: int = 512
  top_m: int = 16
  top_r: int = 4
  max_scan: int = 2048
  scan_chunk: int = 64
  early_stop_eps: float = 1e-3
  start_threshold: float = 0.5
  trusted_survival: float = 0.9
  branch_threshold: float = 0.8
  verify_cost_ratio: float = 0.05
  end_cost_ratio: float = 0.0023
  replay_cost: float = 1.0

@dataclass(slots=True)
class DraftState:
  anchors: torch.Tensor
  tokens: torch.Tensor
  conf: torch.Tensor
  h: torch.Tensor
  base_logits: torch.Tensor
  probs: torch.Tensor | None

  def trusted_prefix(self, row, min_survival):
    surv = self.conf[row].float().cumprod(0)
    keep = int((surv >= min_survival).sum().item())
    return self.tokens[row, :keep].tolist()

  def best_draft(self, row, max_len, verify_cost_ratio, replay_cost):
    limit = min(self.tokens.size(1), max_len)
    if limit <= 0:
      return [], 1.0
    surv = self.conf[row, :limit].float().cumprod(0)
    b = torch.arange(1, limit + 1, device=surv.device, dtype=torch.float32)
    exp_emitted = 1.0 + surv.cumsum(0)
    cost = 1.0 + verify_cost_ratio * b + replay_cost * (1.0 - surv)
    utils = exp_emitted / cost
    idx = int(utils.argmax().item())
    util = float(utils[idx].item())
    if util <= 1.0:
      return [], 1.0
    return self.tokens[row, :idx + 1].tolist(), util

class MixBackbone(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.block_size = cfg.block_size
    self.mask_emb = nn.Parameter(torch.empty(cfg.dim))
    nn.init.normal_(self.mask_emb, std=cfg.dim ** -0.5)
    self.fusion = HiddenFusion(
      cfg.hidden_size, cfg.dim, len(cfg.hidden_layers),
    )
    self.layers = nn.ModuleList(
      DraftBlock(cfg.dim, cfg.num_heads) for _ in range(cfg.num_draft_layers)
    )

  def encode_context(self, hiddens, positions):
    ctx = self.fusion(hiddens)
    return tuple(layer.project_kv(ctx, positions) for layer in self.layers)

  def _pack_blocks(self, anchor_emb):
    b = anchor_emb.size(0)
    mask = self.mask_emb.to(anchor_emb.dtype)
    masks = mask[None, None].expand(b, self.block_size, -1)
    return torch.cat((anchor_emb[:, None], masks), dim=1)

  def forward_blocks(self, anchor_emb, anchor_pos, ctx_kvs, attn_mask):
    x = self._pack_blocks(anchor_emb)
    offs = torch.arange(self.block_size + 1, device=x.device)
    pos = anchor_pos[:, None] + offs[None, :]
    for layer, ctx_kv in zip(self.layers, ctx_kvs):
      x = layer(x, pos, ctx_kv, attn_mask)
    return x[:, 1:]

  def forward_train_seq(self, prefix_hiddens, anchor_emb, anchors):
    device = anchor_emb.device
    t_len = len(prefix_hiddens[0])
    n = len(anchors)
    s = self.block_size + 1
    ctx_pos = torch.arange(t_len, device=device)
    ctx_kvs = self.encode_context(prefix_hiddens, ctx_pos)
    x = self._pack_blocks(anchor_emb).reshape(1, n * s, -1)
    offs = torch.arange(s, device=device)
    pos = (anchors[:, None] + offs[None, :]).reshape(1, n * s)
    blk_id = torch.arange(n, device=device).repeat_interleave(s)
    ctx_mask = ctx_pos[None, :] < anchors[blk_id][:, None]
    blk_mask = blk_id[:, None] == blk_id[None, :]
    mask = torch.cat((ctx_mask, blk_mask), dim=1)[None, None]
    for layer, (k_ctx, v_ctx) in zip(self.layers, ctx_kvs):
      x = layer(x, pos, (k_ctx[None], v_ctx[None]), mask)
    return x.view(n, s, -1)[:, 1:]

class MixDraft(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.cfg = cfg
    self.embed_proj = nn.Linear(cfg.hidden_size, cfg.dim, bias=False)
    self.backbone = MixBackbone(cfg)
    self.markov = LowRankMarkovHead(
      cfg.vocab_size, cfg.dim, cfg.markov_rank, cfg.markov_type,
    )
    self.conf_head = ConfidenceHead(cfg.dim, cfg.markov_rank, cfg.block_size)
    self.to_target = nn.Linear(cfg.dim, cfg.hidden_size, bias=False)

  def encode_context(self, hiddens, positions):
    return self.backbone.encode_context(hiddens, positions)

  def forward_train(
    self, prefix_hiddens, anchors, anchor_tokens, target_tokens,
    embed_tokens, lm_head,
  ):
    anchor_emb = self.embed_proj(embed_tokens(anchor_tokens))
    h = self.backbone.forward_train_seq(prefix_hiddens, anchor_emb, anchors)
    base_logits = lm_head(self.to_target(h))
    prev_tokens = torch.cat((anchor_tokens[:, None], target_tokens[:, :-1]), 1)
    m = self.markov.features(h, prev_tokens)
    logits = base_logits + self.markov.w2(m)
    return logits, self.conf_head(h, m, False)

  def _rollout_logits(self, h, base_logits, anchor_tokens, temperature):
    prev_tok, state = anchor_tokens, None
    tokens, m_steps, p_steps = [], [], []
    for k in range(self.cfg.block_size):
      bias, m_k, state = self.markov.step(h[:, k], prev_tok, state)
      prev_tok, step_p = sample_tokens(base_logits[:, k] + bias, temperature)
      tokens.append(prev_tok)
      m_steps.append(m_k)
      if step_p is not None:
        p_steps.append(step_p)
    probs = torch.stack(p_steps, dim=1) if p_steps else None
    return torch.stack(tokens, dim=1), torch.stack(m_steps, dim=1), probs

  def rollout(self, h, anchor_tokens, lm_head, temperature):
    base_logits = lm_head(self.to_target(h))
    return self._rollout_logits(h, base_logits, anchor_tokens, temperature)

  @torch.inference_mode()
  def forward_draft(
    self, ctx_kvs, ctx_lens, anchor_tokens, embed_tokens, lm_head, temperature,
  ):
    b = anchor_tokens.size(0)
    c_max = ctx_kvs[0][0].size(1)
    if b > 1 and (ctx_lens != c_max).any():
      c_pos = torch.arange(c_max, device=anchor_tokens.device)
      ctx_ok = c_pos[None, :] < ctx_lens[:, None]
      blk_ok = ctx_ok.new_ones((b, self.cfg.block_size + 1))
      attn_mask = torch.cat((ctx_ok, blk_ok), dim=1)[:, None, None, :]
    else:
      attn_mask = None
    anchor_emb = self.embed_proj(embed_tokens(anchor_tokens))
    h = self.backbone.forward_blocks(anchor_emb, ctx_lens, ctx_kvs, attn_mask)
    base_logits = lm_head(self.to_target(h))
    tokens, m, probs = self._rollout_logits(
      h, base_logits, anchor_tokens, temperature,
    )
    return DraftState(
      anchors=anchor_tokens,
      tokens=tokens,
      conf=self.conf_head(h, m, True),
      h=h,
      base_logits=base_logits,
      probs=probs,
    )

  @torch.inference_mode()
  def draft(
    self, ctx_kvs, ctx_lens, anchor_tokens, embed_tokens, lm_head, temperature,
  ):
    state = self.forward_draft(
      ctx_kvs, ctx_lens, anchor_tokens, embed_tokens, lm_head, temperature,
    )
    return state.tokens.tolist(), state.conf, state.probs

  @torch.inference_mode()
  def score_candidates(self, state, row, cand_tokens, temperature):
    steps = cand_tokens.size(1)
    m_cands = cand_tokens.size(0)
    h = state.h[row:row + 1, :steps].expand(m_cands, -1, -1)
    anchor = state.anchors[row].view(1, 1).expand(m_cands, 1)
    prev_tokens = torch.cat((anchor, cand_tokens[:, :-1]), dim=1)
    m = self.markov.features(h, prev_tokens)
    logits = (
      state.base_logits[row:row + 1, :steps] + self.markov.w2(m)
    ).float()
    if temperature > 0.0:
      logits = (logits - logits.amax(dim=-1, keepdim=True)) / temperature
    log_probs = logits.log_softmax(dim=-1)
    return log_probs.gather(-1, cand_tokens.unsqueeze(-1)).squeeze(-1).sum(1)

class MixStart(FeatureEncoder):
  def __init__(self, cfg):
    super().__init__(cfg.hidden_size, cfg.dim)
    d = cfg.dim
    n_heads = cfg.num_heads
    while n_heads > 1 and (d % n_heads or (d // n_heads) % 2):
      n_heads //= 2
    self.min_copy = cfg.min_copy
    self.query_encoder = FeatureEncoder(cfg.hidden_size, d)
    self.d = d
    self.n_heads = n_heads
    self.coarse_window = cfg.coarse_window
    self.right_window = cfg.right_window
    self.top_m = cfg.top_m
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

  @torch.inference_mode()
  def locate_topk(self, x, candidates, *, qkv, q, top_r, threshold):
    if not candidates:
      return 0.0, []
    visible = len(x)
    vis_t = x.new_tensor([visible], dtype=torch.long)
    positions, overlaps = x.new_tensor(candidates, dtype=torch.long).T
    pos = positions[None]
    valid = (pos >= 0) & (pos <= visible - self.min_copy)
    safe = pos.clamp_min(0).minimum(vis_t[:, None] - 1)
    q_rot, k_rot, v = qkv
    suffix = overlaps[None].to(x.dtype).log1p()[..., None]
    k = len(candidates)
    virt = self.cand_init(torch.cat((q[:, None].expand(-1, k, -1), suffix), -1))
    xw, qw, kw, vw, cmask = self._window(
      x, q_rot, k_rot, v, safe, vis_t, self.coarse_window, valid,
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
      x, q_rot, k_rot, v, top_safe, vis_t, self.right_window, top_valid,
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

class MixEnd(FeatureEncoder):
  def __init__(self, cfg):
    super().__init__(cfg.hidden_size, cfg.dim)
    d = cfg.dim
    n_heads = GDNBlock.N_HEADS
    while n_heads > 1 and d % n_heads:
      n_heads //= 2
    self.query_encoder = FeatureEncoder(cfg.hidden_size, d)
    self.x_eos = nn.Parameter(torch.zeros(d))
    self.block = GDNBlock(d, n_heads)
    self.stop_head = GatedMLP(2 * d, d, 1)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  @torch.inference_mode()
  def locate_utility(
    self, x, left, *, q, p_copy, agree, cfg, max_draft_len,
  ):
    v = len(x)
    span_cap = min(v - left, cfg.max_scan, max_draft_len + 1)
    if span_cap < cfg.min_copy:
      return 0, -math.inf
    q_vec = x[v - 1:v] if q is None else q.reshape(1, -1).to(x.dtype)
    src = slice_source(x, v, left, span_cap, self.x_eos)
    logits, conv, recur, log_surv, start = [], None, None, 0.0, 0
    while start < len(src):
      end = min(start + cfg.scan_chunk, len(src))
      block = src[start:end]
      if start == 0:
        block = torch.cat((q_vec, block), dim=0)
      out, conv, recur = self.block.forward_seq(block, conv, recur)
      feat = out[1:] if start == 0 else out
      q_exp = q_vec.to(feat.dtype).expand_as(feat)
      scores = self.stop_head(torch.cat((feat, q_exp), dim=-1)).squeeze(-1)
      logits.append(scores)
      log_surv += chunk_survival(scores[None], start, cfg.min_copy)
      start = end
      scanned = min(start - 1, span_cap - 1)
      if start > cfg.min_copy and scanned > 0:
        tail = 1.0 if agree is None else float(agree[scanned - 1])
        if tail < cfg.branch_threshold:
          break
        if (
          cfg.early_stop_eps > 0
          and p_copy * math.exp(log_surv) * tail < cfg.early_stop_eps
        ):
          break
    n_extra = min(start - 2, span_cap - 1)
    if n_extra < cfg.min_copy - 1:
      return 0, -math.inf
    all_logits = torch.cat(logits, dim=0).float()
    offs = torch.arange(all_logits.numel(), device=x.device)
    cont = F.logsigmoid(-all_logits).masked_fill(offs < cfg.min_copy, 0.0)
    r_surv = cont[:-1].cumsum(0)[1:n_extra + 1].exp()
    ag = (
      torch.ones(n_extra, device=x.device, dtype=torch.float32)
      if agree is None
      else agree[:n_extra].to(device=x.device, dtype=torch.float32)
    )
    tok_surv = p_copy * r_surv * ag
    d_idx = torch.arange(1, n_extra + 1, device=x.device)
    branch_ok = (ag >= cfg.branch_threshold).cumprod(0).bool()
    valid = (d_idx >= cfg.min_copy - 1) & branch_ok
    exp_emitted = 1.0 + tok_surv.cumsum(0)
    cost = (
      1.0 + cfg.end_cost_ratio * d_idx.float()
      + cfg.replay_cost * (1.0 - tok_surv)
    )
    utility = (exp_emitted / cost).masked_fill(~valid, -math.inf)
    best_idx = int(utility.argmax().item())
    best_util = float(utility[best_idx].item())
    if not math.isfinite(best_util):
      return 0, -math.inf
    return best_idx + 1, best_util

class Mix(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.cfg = cfg
    self.draft = MixDraft(self.cfg)
    self.start = MixStart(self.cfg)
    self.end = MixEnd(self.cfg)

  def load_components(self, dspark, start, end):
    pairs = ((self.draft, dspark), (self.start, start), (self.end, end))
    for mod, src in pairs:
      if src is not None:
        state = src.state_dict() if isinstance(src, nn.Module) else src
        mod.load_state_dict(state)
    return self

from dataclasses import dataclass

import torch
from torch import nn

from ..common.blocks import ConfidenceHead, DraftBlock, LowRankMarkovHead
from ..common.encoder import HiddenFusion
from ..engine.sampling import sample_tokens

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

class ParallelBackbone(nn.Module):
  def __init__(self, params):
    super().__init__()
    d = params.dspark
    m = params.model
    s = params.spec
    self.block_size = d.block_size
    self.mask_emb = nn.Parameter(torch.empty(d.draft_dim))
    nn.init.normal_(self.mask_emb, std=d.draft_dim ** -0.5)
    self.fusion = HiddenFusion(
      m.hidden_size, d.draft_dim, len(s.hidden_layers),
    )
    self.layers = nn.ModuleList(
      DraftBlock(d.draft_dim, d.num_heads) for _ in range(d.num_layers)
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

class DSparkModel(nn.Module):
  def __init__(self, params):
    super().__init__()
    self.params = params
    d = params.dspark
    m = params.model
    self.embed_proj = nn.Linear(m.hidden_size, d.draft_dim, bias=False)
    self.backbone = ParallelBackbone(params)
    self.markov = LowRankMarkovHead(
      m.vocab_size, d.draft_dim, d.markov_rank, d.markov_type,
    )
    self.conf_head = ConfidenceHead(d.draft_dim, d.markov_rank, d.block_size)
    self.to_target = nn.Linear(d.draft_dim, m.hidden_size, bias=False)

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
    for k in range(self.params.dspark.block_size):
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
      blk_ok = ctx_ok.new_ones((b, self.params.dspark.block_size + 1))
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

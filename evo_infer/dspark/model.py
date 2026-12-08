from dataclasses import dataclass

import torch
from torch import nn

from ..common.blocks import ConfidenceHead, DraftBlock, LowRankMarkovHead
from ..common.encoder import HIDDEN_LAYERS, HiddenFusion
from ..engine.sampling import sample_tokens

@dataclass(slots=True)
class DSparkConfig:
  block_size: int = 8
  num_layers: int = 2
  hidden_size: int = 5120
  draft_dim: int = 512
  num_heads: int = 8
  markov_rank: int = 256
  markov_type: str = "vanilla"
  vocab_size: int = 248320
  hidden_layers: tuple[int, ...] = HIDDEN_LAYERS
  loss_decay_gamma: float = 4.0
  tv_weight: float = 1.0
  conf_weight: float = 1.0

class ParallelBackbone(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.block_size = cfg.block_size
    self.mask_emb = nn.Parameter(torch.empty(cfg.draft_dim))
    nn.init.normal_(self.mask_emb, std=cfg.draft_dim ** -0.5)
    self.fusion = HiddenFusion(
      cfg.hidden_size, cfg.draft_dim, len(cfg.hidden_layers),
    )
    self.layers = nn.ModuleList(
      DraftBlock(cfg.draft_dim, cfg.num_heads) for _ in range(cfg.num_layers)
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
  def __init__(self, cfg):
    super().__init__()
    self.cfg = cfg
    self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.draft_dim)
    self.backbone = ParallelBackbone(cfg)
    self.markov = LowRankMarkovHead(
      cfg.vocab_size, cfg.draft_dim, cfg.markov_rank, cfg.markov_type,
    )
    self.conf_head = ConfidenceHead(
      cfg.draft_dim, cfg.markov_rank, cfg.block_size,
    )
    self.to_target = nn.Linear(cfg.draft_dim, cfg.hidden_size, bias=False)

  def encode_context(self, hiddens, positions):
    return self.backbone.encode_context(hiddens, positions)

  def forward_train(
    self, prefix_hiddens, anchors, anchor_tokens, target_tokens, lm_head,
  ):
    h = self.backbone.forward_train_seq(
      prefix_hiddens, self.tok_emb(anchor_tokens), anchors,
    )
    base_logits = lm_head(self.to_target(h))
    prev_tokens = torch.cat((anchor_tokens[:, None], target_tokens[:, :-1]), 1)
    m = self.markov.features(h, prev_tokens)
    logits = base_logits + self.markov.w2(m)
    return logits, self.conf_head(h, m, False)

  def rollout(self, h, anchor_tokens, lm_head, temperature):
    base_logits = lm_head(self.to_target(h))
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

  @torch.inference_mode()
  def draft(self, ctx_kvs, ctx_lens, anchor_tokens, lm_head, temperature):
    b = anchor_tokens.size(0)
    c_max = ctx_kvs[0][0].size(1)
    if b > 1 and (ctx_lens != c_max).any():
      c_pos = torch.arange(c_max, device=anchor_tokens.device)
      ctx_ok = c_pos[None, :] < ctx_lens[:, None]
      blk_ok = ctx_ok.new_ones((b, self.cfg.block_size + 1))
      attn_mask = torch.cat((ctx_ok, blk_ok), dim=1)[:, None, None, :]
    else:
      attn_mask = None
    h = self.backbone.forward_blocks(
      self.tok_emb(anchor_tokens), ctx_lens, ctx_kvs, attn_mask,
    )
    tokens, m, probs = self.rollout(h, anchor_tokens, lm_head, temperature)
    return tokens.tolist(), self.conf_head(h, m, True), probs

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..model.mlp import GatedMLP
from ..model.norm import RMSNorm
from ..ops.rope import apply_interleaved_rope

HIDDEN_LAYERS = (3, 19, 47, 63)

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

class HiddenFusion(nn.Module):
  def __init__(self, d_model, draft_dim, num_layers):
    super().__init__()
    self.norms = nn.ModuleList(RMSNorm(d_model) for _ in range(num_layers))
    self.projs = nn.ModuleList(
      nn.Linear(d_model, draft_dim, bias=False) for _ in range(num_layers)
    )
    self.out_norm = RMSNorm(draft_dim)

  def forward(self, hiddens):
    fused = sum(
      proj(norm(h))
      for h, norm, proj in zip(hiddens, self.norms, self.projs)
    )
    return self.out_norm(fused)

class DraftBlock(nn.Module):
  def __init__(self, draft_dim, num_heads):
    super().__init__()
    assert draft_dim % num_heads == 0 and (draft_dim // num_heads) % 2 == 0
    self.num_heads = num_heads
    self.head_dim = draft_dim // num_heads
    self.attn_norm = RMSNorm(draft_dim)
    self.q_proj = nn.Linear(draft_dim, draft_dim, bias=False)
    self.k_proj = nn.Linear(draft_dim, draft_dim, bias=False)
    self.v_proj = nn.Linear(draft_dim, draft_dim, bias=False)
    self.attn_out = nn.Linear(draft_dim, draft_dim, bias=False)
    self.ffn = GatedMLP(draft_dim, draft_dim, draft_dim)

  def project_kv(self, ctx, positions):
    h = self.attn_norm(ctx)
    shape = (*ctx.shape[:-1], self.num_heads, self.head_dim)
    k = apply_interleaved_rope(self.k_proj(h).view(shape), positions[..., None])
    v = self.v_proj(h).view(shape)
    return k, v

  def forward(self, x, pos, ctx_kv, attn_mask=None):
    b, s, d = x.shape
    nh, hd = self.num_heads, self.head_dim
    h = self.attn_norm(x)
    q = apply_interleaved_rope(
      self.q_proj(h).view(b, s, nh, hd), pos[..., None],
    )
    k_blk = apply_interleaved_rope(
      self.k_proj(h).view(b, s, nh, hd), pos[..., None],
    )
    v_blk = self.v_proj(h).view(b, s, nh, hd)
    k_ctx, v_ctx = ctx_kv
    k = torch.cat((k_ctx, k_blk), dim=1).transpose(1, 2)
    v = torch.cat((v_ctx, v_blk), dim=1).transpose(1, 2)
    out = F.scaled_dot_product_attention(
      q.transpose(1, 2), k, v, attn_mask=attn_mask,
    )
    x = x + self.attn_out(out.transpose(1, 2).reshape(b, s, d))
    return x + self.ffn(x)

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

  def forward_blocks(self, anchor_emb, anchor_pos, ctx_kvs, attn_mask=None):
    x = self._pack_blocks(anchor_emb)
    offs = torch.arange(self.block_size + 1, device=x.device)
    pos = anchor_pos[:, None] + offs[None, :]
    for layer, ctx_kv in zip(self.layers, ctx_kvs):
      x = layer(x, pos, ctx_kv, attn_mask=attn_mask)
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
      x = layer(x, pos, (k_ctx[None], v_ctx[None]), attn_mask=mask)
    return x.view(n, s, -1)[:, 1:]

class LowRankMarkovHead(nn.Module):
  def __init__(self, vocab_size, draft_dim, markov_rank, markov_type="vanilla"):
    super().__init__()
    assert markov_type in ("vanilla", "gated", "rnn")
    self.markov_type = markov_type
    self.w1 = nn.Embedding(vocab_size, markov_rank)
    self.w2 = nn.Linear(markov_rank, vocab_size, bias=False)
    if markov_type == "gated":
      self.gate = nn.Linear(draft_dim, markov_rank, bias=False)
    elif markov_type == "rnn":
      self.recur = nn.Linear(markov_rank, markov_rank, bias=False)

  def features(self, h, prev_tokens):
    emb = self.w1(prev_tokens)
    if self.markov_type == "vanilla":
      return emb
    if self.markov_type == "gated":
      return self.gate(h).sigmoid() * emb
    states, state = [], None
    for emb_k in emb.unbind(1):
      state = (emb_k if state is None else emb_k + self.recur(state)).tanh()
      states.append(state)
    return torch.stack(states, dim=1)

  def step(self, h_k, prev_tok, state=None):
    emb = self.w1(prev_tok)
    if self.markov_type == "vanilla":
      m_k = emb
    elif self.markov_type == "gated":
      m_k = self.gate(h_k).sigmoid() * emb
    else:
      state = (emb if state is None else emb + self.recur(state)).tanh()
      m_k = state
    return self.w2(m_k), m_k, state

class ConfidenceHead(nn.Module):
  def __init__(self, draft_dim, markov_rank, block_size):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(draft_dim + markov_rank, draft_dim),
      nn.GELU(),
      nn.Linear(draft_dim, 1),
    )
    self.register_buffer("temps", torch.ones(block_size))

  def logits(self, h, m):
    return self.net(torch.cat((h, m), dim=-1)).squeeze(-1).float()

  def forward(self, h, m, *, calibrated=True):
    z = self.logits(h, m)
    if calibrated:
      z = z / self.temps.to(z.device)
    return z.sigmoid()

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
    return logits, self.conf_head(h, m, calibrated=False)

  def rollout(self, h, anchor_tokens, lm_head):
    base_logits = lm_head(self.to_target(h))
    prev_tok, state = anchor_tokens, None
    tokens, m_steps = [], []
    for k in range(self.cfg.block_size):
      bias, m_k, state = self.markov.step(h[:, k], prev_tok, state)
      prev_tok = (base_logits[:, k] + bias).argmax(dim=-1)
      tokens.append(prev_tok)
      m_steps.append(m_k)
    return torch.stack(tokens, dim=1), torch.stack(m_steps, dim=1)

  @torch.inference_mode()
  def draft(self, ctx_kvs, ctx_lens, anchor_tokens, lm_head):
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
      self.tok_emb(anchor_tokens), ctx_lens, ctx_kvs, attn_mask=attn_mask,
    )
    tokens, m = self.rollout(h, anchor_tokens, lm_head)
    return tokens.tolist(), self.conf_head(h, m)

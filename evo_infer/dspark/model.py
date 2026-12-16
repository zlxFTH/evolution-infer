import torch
from torch import nn

from ..engine.sampling import sample_tokens
from ..params import RMS_NORM_EPS
from ..utils.feature_encoder import FeatureEncoder
from ..utils.norm import RMSNorm
from .cache import build_paged_ctx
from .heads import ConfHead, MarkovHead
from .layer import Layer

class Model(nn.Module):
  def __init__(self, params):
    super().__init__()
    self.params = params
    dim = params.model.hidden_size
    d   = params.dspark

    self.normal_size = d.normal_size
    self.mask_emb    = nn.Parameter(torch.empty(dim))
    nn.init.normal_(self.mask_emb, std=dim ** -0.5)

    self.src_encoder = FeatureEncoder(params, dim)
    self.layers      = nn.ModuleList(Layer(params) for _ in range(d.num_layers))
    self.out_norm    = RMSNorm(dim, RMS_NORM_EPS)
    self.markov      = MarkovHead(params)
    self.conf_head   = ConfHead(params)

  def prepare(self):
    for layer in self.layers:
      layer.prepare()

  def encode(self, hiddens, pos):
    ctx = self.src_encoder(hiddens)
    return tuple(layer.project_kv(ctx, pos) for layer in self.layers)

  def pack_blocks(self, tok_emb):
    masks = self.mask_emb.to(tok_emb.dtype)[None, None].expand(
      tok_emb.size(0), self.normal_size, -1,
    )
    return torch.cat((tok_emb[:, None], masks), dim=1)

  def forward(self, x, pos, cache, paged_ctx, intra_mask):
    for i, layer in enumerate(self.layers):
      x = layer(x, pos, cache.k[i], cache.v[i], paged_ctx, intra_mask)
    return self.out_norm(x)

  def rollout(self, h, base_logits, last_tokens, embed_tokens, temperature):
    gates = self.markov.gate(h).sigmoid()
    prev  = last_tokens
    tokens, m_steps, p_steps = [], [], []

    for k in range(self.normal_size):
      m_k  = gates[:, k] * self.markov.in_proj(embed_tokens(prev))
      bias = self.markov.w2(m_k)
      prev, step_p = sample_tokens(base_logits[:, k].add_(bias), temperature)
      tokens.append(prev)
      m_steps.append(m_k)
      if step_p is not None:
        p_steps.append(step_p)

    probs = torch.stack(p_steps, dim=1) if p_steps else None
    return torch.stack(tokens, dim=1), torch.stack(m_steps, dim=1), probs

  @torch.inference_mode()
  def draft(
    self, cache, block_tables, ctx_lens, last_ids,
    embed_tokens, lm_head, temperature,
  ):
    dev      = cache.k[0].device
    last_tok = torch.tensor(last_ids, dtype=torch.long, device=dev)

    # 1. Pack [last_tok, MASK * normal_size] per sequence with positions.
    blocks  = self.pack_blocks(embed_tokens(last_tok))
    b, s, _ = blocks.shape
    starts  = torch.tensor(ctx_lens, dtype=torch.long, device=dev)
    pos     = (starts[:, None] + torch.arange(s, device=dev)).flatten()
    pctx    = build_paged_ctx(block_tables, ctx_lens, [s] * b, dev)

    # 2. Run 4 paged layers and keep only the normal_size MASK positions.
    h = self(blocks.flatten(0, 1), pos, cache, pctx, None)
    h = h.view(b, s, -1)[:, 1:]

    # 3. Parallel lm_head + lightweight 8-step Markov rollout + confidence.
    tokens, m, probs = self.rollout(
      h, lm_head(h), last_tok, embed_tokens, temperature,
    )
    return tokens.tolist(), self.conf_head(h, m), probs

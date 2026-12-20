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
  def draft_greedy_tensors(
    self, last_tok, pos, cache, paged_ctx, embed_tokens, lm_head,
    return_logits=False,
  ):
    blocks = self.pack_blocks(embed_tokens(last_tok))
    b, s, _ = blocks.shape
    h = self(blocks.flatten(0, 1), pos, cache, paged_ctx, None)
    h = h.view(b, s, -1)[:, 1:]
    base_logits = lm_head(h)
    gates = self.markov.gate(h).sigmoid()
    prev = last_tok
    tokens, m_steps = [], []
    for k in range(self.normal_size):
      m_k = gates[:, k] * self.markov.in_proj(embed_tokens(prev))
      base_logits[:, k].add_(self.markov.w2(m_k))
      prev = base_logits[:, k].argmax(dim=-1)
      tokens.append(prev)
      m_steps.append(m_k)
    tok_t = torch.stack(tokens, dim=1)
    m_t = torch.stack(m_steps, dim=1)
    step_conf = self.conf_head(h, m_t).float()
    pre_probs = step_conf.cumprod(dim=1)
    if not return_logits:
      return tok_t, pre_probs
    return tok_t, pre_probs, step_conf, base_logits

  @torch.inference_mode()
  def draft(
    self, cache, block_tables, ctx_lens, last_ids,
    embed_tokens, lm_head, temperature,
  ):
    dev      = cache.k[0].device
    last_tok = torch.tensor(last_ids, dtype=torch.long, device=dev)
    s        = self.normal_size + 1
    b        = len(last_ids)
    starts   = torch.tensor(ctx_lens, dtype=torch.long, device=dev)
    pos      = (starts[:, None] + torch.arange(s, device=dev)).flatten()
    pctx     = build_paged_ctx(block_tables, ctx_lens, [s] * b, dev)

    if temperature == 0.0:
      tok_t, pre_probs = self.draft_greedy_tensors(
        last_tok, pos, cache, pctx, embed_tokens, lm_head,
      )
      return tok_t.tolist(), pre_probs.tolist(), None

    blocks = self.pack_blocks(embed_tokens(last_tok))
    h = self(blocks.flatten(0, 1), pos, cache, pctx, None)
    h = h.view(b, s, -1)[:, 1:]
    tokens, m, probs = self.rollout(
      h, lm_head(h), last_tok, embed_tokens, temperature,
    )
    pre_probs = self.conf_head(h, m).float().cumprod(dim=1)
    return tokens.tolist(), pre_probs.tolist(), probs

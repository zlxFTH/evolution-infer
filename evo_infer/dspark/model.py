import torch
from torch import nn

from ..engine.sampling import sample_tokens
from ..utils.encoder import FeatureEncoder
from ..utils.norm import RMSNorm
from .heads import ConfHead, MarkovHead, VerifyHead
from .layer import Layer
from .session import build_paged_ctx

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
    self.out_norm    = RMSNorm(dim)
    self.markov      = MarkovHead(params)
    self.conf_head   = ConfHead(params)
    self.verify_head = VerifyHead(params)

  def encode(self, hiddens, pos):
    ctx = self.src_encoder(hiddens)
    return tuple(layer.project_kv(ctx, pos) for layer in self.layers)

  def pack_blocks(self, tok_emb):
    masks = self.mask_emb.to(tok_emb.dtype)[None, None].expand(
      tok_emb.size(0), self.normal_size, -1,
    )
    return torch.cat((tok_emb[:, None], masks), dim=1)

  def forward_layers(self, x, pos, ctx_kvs, attn_mask):
    for layer, ctx_kv in zip(self.layers, ctx_kvs):
      x = layer(x, pos, ctx_kv, attn_mask)
    return self.out_norm(x)

  def forward_paged(self, x, pos, cache, paged_ctx, intra_mask):
    for i, layer in enumerate(self.layers):
      x = layer.forward_paged(
        x, pos, cache.k[i], cache.v[i], paged_ctx, intra_mask,
      )
    return self.out_norm(x)

  def verify_logits(self, h, cand_tokens, embed_tokens, lm_head):
    dot = (h.float() * lm_head.weight[cand_tokens].float()).sum(
      dim=-1, keepdim=True,
    )
    return self.verify_head(h, embed_tokens(cand_tokens), dot)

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
    b, s     = len(ctx_lens), self.normal_size + 1
    ctx_t    = torch.tensor(ctx_lens, dtype=torch.long, device=dev)
    last_tok = torch.tensor(last_ids, dtype=torch.long, device=dev)
    x        = self.pack_blocks(embed_tokens(last_tok)).reshape(b * s, -1)
    pos      = (ctx_t[:, None] + torch.arange(s, device=dev)).reshape(b * s)
    pctx     = build_paged_ctx(block_tables, ctx_lens, [s] * b, dev)
    h        = self.forward_paged(x, pos, cache, pctx, None).view(b, s, -1)
    h        = h[:, 1:]
    tokens, m, probs = self.rollout(
      h, lm_head(h), last_tok, embed_tokens, temperature,
    )
    return tokens.tolist(), self.conf_head(h, m, True), probs

  @torch.inference_mode()
  def verify_prefix(
    self, cache, block_table, ctx_len, prefix_tokens, embed_tokens, lm_head,
  ):
    w = prefix_tokens.numel() - 1
    assert w >= 1
    dev  = prefix_tokens.device
    pos  = torch.arange(ctx_len, ctx_len + w, device=dev)
    pctx = build_paged_ctx([block_table], [ctx_len], [w], dev)
    h    = self.forward_paged(
      embed_tokens(prefix_tokens[:-1]), pos, cache, pctx, "causal",
    )
    return self.verify_logits(
      h, prefix_tokens[1:], embed_tokens, lm_head,
    ).sigmoid()

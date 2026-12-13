import torch
import torch.nn.functional as F
from torch import nn

from ..engine.sampling import sample_tokens
from ..utils.encoder import FeatureEncoder
from ..utils.norm import RMSNorm
from .blocks import ConfidenceHead, DraftBlock, LowRankMarkovHead, VerifyHead

class Model(nn.Module):
  def __init__(self, params):
    super().__init__()

    self.params = params
    m   = params.model
    d   = params.dspark
    dim = m.hidden_size

    self.normal_size = d.normal_size
    self.mask_emb    = nn.Parameter(torch.empty(dim))
    nn.init.normal_(self.mask_emb, std=dim ** -0.5)
    self.src_encoder = FeatureEncoder(params, dim)
    self.layers      = nn.ModuleList(
      DraftBlock(dim, d.num_heads, d.num_kv_heads, d.head_dim, m.base)
      for _ in range(d.num_layers)
    )
    self.out_norm    = RMSNorm(dim)
    self.markov      = LowRankMarkovHead(m.vocab_size, dim, d.markov_rank)
    self.conf_head   = ConfidenceHead(
      dim, d.markov_rank, d.head_hidden, d.normal_size,
    )
    self.verify_head = VerifyHead(dim, d.head_hidden)

  def encode(self, hiddens, pos):
    ctx = self.src_encoder(hiddens)
    return tuple(layer.project_kv(ctx, pos) for layer in self.layers)

  def _pack_blocks(self, tok_emb):
    masks = self.mask_emb.to(tok_emb.dtype)[None, None].expand(
      tok_emb.size(0), self.normal_size, -1,
    )
    return torch.cat((tok_emb[:, None], masks), dim=1)

  def forward_layers(self, x, pos, ctx_kvs, attn_mask):
    for layer, ctx_kv in zip(self.layers, ctx_kvs):
      x = layer(x, pos, ctx_kv, attn_mask)
    return self.out_norm(x)

  def _run_packed(self, ctx_kvs, x, pos, seq_starts, intra_mask):
    ctx_pos  = torch.arange(ctx_kvs[0][0].size(0), device=x.device)
    ctx_mask = ctx_pos[None, :] < seq_starts[:, None]
    mask     = torch.cat((ctx_mask, intra_mask), dim=1)[None, None]
    batch_kv = tuple((k[None], v[None]) for k, v in ctx_kvs)
    return self.forward_layers(x[None], pos[None], batch_kv, mask)[0]

  def verify_logits(self, h, cand_tokens, embed_tokens, lm_head):
    dot = (h.float() * lm_head.weight[cand_tokens].float()).sum(
      dim=-1, keepdim=True,
    )
    return self.verify_head.logits(h, embed_tokens(cand_tokens), dot)

  def blocks_hidden(self, ctx_kvs, starts, start_tokens, embed_tokens):
    dev    = starts.device
    n, s   = len(starts), self.normal_size + 1
    x      = self._pack_blocks(embed_tokens(start_tokens)).reshape(n * s, -1)
    pos    = (starts[:, None] + torch.arange(s, device=dev)).reshape(n * s)
    blk_id = torch.arange(n, device=dev).repeat_interleave(s)
    intra  = blk_id[:, None] == blk_id[None, :]
    h      = self._run_packed(ctx_kvs, x, pos, starts[blk_id], intra)
    return h.view(n, s, -1)[:, 1:]

  def score_blocks(self, h, start_tokens, target_tokens, embed_tokens, lm_head):
    prev = torch.cat((start_tokens[:, None], target_tokens[:, :-1]), dim=1)
    m    = self.markov.features(h, embed_tokens(prev))
    return lm_head(h) + self.markov.w2(m), self.conf_head(h, m, False)

  def forward_train(
    self, prefix_hiddens, starts, start_tokens, target_tokens,
    embed_tokens, lm_head,
  ):
    ctx_pos = torch.arange(len(prefix_hiddens[0]), device=starts.device)
    ctx_kvs = self.encode(prefix_hiddens, ctx_pos)
    h       = self.blocks_hidden(ctx_kvs, starts, start_tokens, embed_tokens)
    return self.score_blocks(
      h, start_tokens, target_tokens, embed_tokens, lm_head,
    )

  def prefix_hidden(
    self, ctx_kvs, starts, prefix_tokens, span_lens, embed_tokens,
  ):
    dev      = prefix_tokens.device
    lens_t   = torch.tensor(span_lens, dtype=torch.long, device=dev)
    span_id  = torch.arange(len(span_lens), device=dev).repeat_interleave(
      lens_t,
    )
    offs     = torch.cat([torch.arange(l, device=dev) for l in span_lens])
    starts_t = torch.tensor(starts, dtype=torch.long, device=dev)
    intra    = (span_id[:, None] == span_id[None, :]) & (
      offs[:, None] >= offs[None, :]
    )
    return self._run_packed(
      ctx_kvs, embed_tokens(prefix_tokens), starts_t[span_id] + offs,
      starts_t[span_id], intra,
    )

  def rollout_logits(
    self, h, base_logits, last_tokens, embed_tokens, temperature,
  ):
    prev = last_tokens
    tokens, m_steps, p_steps = [], [], []
    for k in range(self.normal_size):
      bias, m_k    = self.markov.step(h[:, k], embed_tokens(prev))
      prev, step_p = sample_tokens(base_logits[:, k] + bias, temperature)
      tokens.append(prev)
      m_steps.append(m_k)
      if step_p is not None:
        p_steps.append(step_p)
    probs = torch.stack(p_steps, dim=1) if p_steps else None
    return torch.stack(tokens, dim=1), torch.stack(m_steps, dim=1), probs

  @torch.inference_mode()
  def draft(
    self, ctx_kvs, ctx_lens, last_tokens, embed_tokens, lm_head, temperature,
  ):
    b, max_c = last_tokens.size(0), ctx_kvs[0][0].size(1)
    mask = None
    if b > 1 and (ctx_lens != max_c).any():
      c_pos  = torch.arange(max_c, device=last_tokens.device)
      ctx_ok = c_pos[None, :] < ctx_lens[:, None]
      blk_ok = ctx_ok.new_ones((b, self.normal_size + 1))
      mask   = torch.cat((ctx_ok, blk_ok), dim=1)[:, None, None, :]
    x   = self._pack_blocks(embed_tokens(last_tokens))
    offs = torch.arange(self.normal_size + 1, device=x.device)
    pos  = ctx_lens[:, None] + offs
    h   = self.forward_layers(x, pos, ctx_kvs, mask)[:, 1:]
    tokens, m, probs = self.rollout_logits(
      h, lm_head(h), last_tokens, embed_tokens, temperature,
    )
    return tokens.tolist(), self.conf_head(h, m, True), probs

  @torch.inference_mode()
  def draft_batch(
    self, sessions, last_ids, embed_tokens, lm_head, temperature,
  ):
    lens   = [s.t for s in sessions]
    device = sessions[0].k[0].device
    if len(sessions) == 1:
      s      = sessions[0]
      padded = tuple((k[: s.t][None], v[: s.t][None]) for k, v in zip(s.k, s.v))
    else:
      max_c = max(lens)
      pad_t = lambda ts: torch.stack([
        F.pad(x[: l], (0, 0, 0, 0, 0, max_c - l)) for x, l in zip(ts, lens)
      ])
      padded = tuple(
        (pad_t([s.k[i] for s in sessions]), pad_t([s.v[i] for s in sessions]))
        for i in range(len(self.layers))
      )
    ctx_lens    = torch.tensor(lens, dtype=torch.long, device=device)
    last_tokens = torch.tensor(last_ids, dtype=torch.long, device=device)
    return self.draft(
      padded, ctx_lens, last_tokens, embed_tokens, lm_head, temperature,
    )

  @torch.inference_mode()
  def verify_prefix(self, ctx_kvs, prefix_tokens, embed_tokens, lm_head):
    # prefix_tokens: 1D LongTensor [last_tok, tok_1, ..., tok_W] (W >= 1).
    w = prefix_tokens.numel() - 1
    assert w >= 1
    ctx_len = ctx_kvs[0][0].size(1)
    dev     = prefix_tokens.device
    pos     = torch.arange(ctx_len, ctx_len + w, device=dev)[None]
    ctx_ok  = torch.ones((w, ctx_len), dtype=torch.bool, device=dev)
    causal  = torch.tril(torch.ones((w, w), dtype=torch.bool, device=dev))
    mask    = torch.cat((ctx_ok, causal), dim=1)[None, None]
    h       = self.forward_layers(
      embed_tokens(prefix_tokens[:-1])[None], pos, ctx_kvs, mask,
    )[0]
    return self.verify_logits(
      h, prefix_tokens[1:], embed_tokens, lm_head,
    ).sigmoid()

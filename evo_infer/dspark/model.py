from collections import deque

import torch
import torch.nn.functional as F
from torch import nn

from ..engine.sampling import sample_tokens
from ..utils.encoder import FeatureEncoder
from ..utils.norm import RMSNorm
from .blocks import ConfidenceHead, DraftBlock, LowRankMarkovHead, VerifyHead

def _build_prefix_trie(last_tok, branches, max_nodes):
  tokens   = [last_tok]
  parents  = [-1]
  depths   = [0]
  children = [{}]
  paths    = [[] for _ in branches]
  queue    = deque((i, 0, 0) for i in range(len(branches)) if branches[i])
  while queue and len(tokens) < max_nodes:
    b_idx, depth, node = queue.popleft()
    tok = branches[b_idx][depth]
    nxt = children[node].get(tok)
    if nxt is None:
      nxt = len(tokens)
      children[node][tok] = nxt
      tokens.append(tok)
      parents.append(node)
      depths.append(depth + 1)
      children.append({})
    paths[b_idx].append(nxt)
    if depth + 1 < len(branches[b_idx]):
      queue.append((b_idx, depth + 1, nxt))
  return tokens, parents, depths, paths

def _trie_causal_mask(parents, ctx_len, device):
  n = len(parents)
  anc = torch.zeros((n, n), dtype=torch.bool, device=device)
  for i, p in enumerate(parents):
    if p >= 0:
      anc[i] = anc[p]
    anc[i, i] = True
  ctx_ok = torch.ones((n, ctx_len), dtype=torch.bool, device=device)
  return torch.cat((ctx_ok, anc), dim=1)[None, None]

class DSparkModel(nn.Module):
  def __init__(self, params):
    super().__init__()
    self.params = params
    m, d = params.model, params.dspark
    dim  = m.hidden_size
    self.block_size  = d.block_size
    self.mask_emb    = nn.Parameter(torch.empty(dim))
    nn.init.normal_(self.mask_emb, std=dim ** -0.5)
    self.fusion      = FeatureEncoder(params, dim)
    self.layers      = nn.ModuleList(
      DraftBlock(dim, d.num_heads, d.num_kv_heads, d.head_dim, m.base)
      for _ in range(d.num_layers)
    )
    self.out_norm    = RMSNorm(dim)
    self.markov      = LowRankMarkovHead(m.vocab_size, dim, d.markov_rank)
    self.conf_head   = ConfidenceHead(
      dim, d.markov_rank, d.head_hidden, d.block_size,
    )
    self.verify_head = VerifyHead(dim, d.head_hidden)

  def encode_context(self, hiddens, positions):
    ctx = self.fusion(hiddens)
    return tuple(layer.project_kv(ctx, positions) for layer in self.layers)

  def _pack_blocks(self, tok_emb):
    b     = tok_emb.size(0)
    masks = self.mask_emb.to(tok_emb.dtype)[None, None].expand(
      b, self.block_size, -1,
    )
    return torch.cat((tok_emb[:, None], masks), dim=1)

  def _forward_layers(self, x, pos, ctx_kvs, attn_mask):
    for layer, ctx_kv in zip(self.layers, ctx_kvs):
      x = layer(x, pos, ctx_kv, attn_mask)
    return self.out_norm(x)

  def verify_logits(self, h, cand_tokens, embed_tokens, lm_head):
    w   = lm_head.weight[cand_tokens]
    dot = (h.float() * w.float()).sum(dim=-1, keepdim=True)
    return self.verify_head.logits(h, embed_tokens(cand_tokens), dot)

  def forward_blocks_train(self, ctx_kvs, t_len, starts, start_emb):
    device   = start_emb.device
    n, s     = len(starts), self.block_size + 1
    ctx_pos  = torch.arange(t_len, device=device)
    x        = self._pack_blocks(start_emb).reshape(1, n * s, -1)
    offs     = torch.arange(s, device=device)
    pos      = (starts[:, None] + offs[None, :]).reshape(1, n * s)
    blk_id   = torch.arange(n, device=device).repeat_interleave(s)
    ctx_mask = ctx_pos[None, :] < starts[blk_id][:, None]
    blk_mask = blk_id[:, None] == blk_id[None, :]
    mask     = torch.cat((ctx_mask, blk_mask), dim=1)[None, None]
    batch_kv = tuple((k[None], v[None]) for k, v in ctx_kvs)
    return self._forward_layers(x, pos, batch_kv, mask).view(n, s, -1)[:, 1:]

  def forward_train_blocks(
    self, ctx_kvs, t_len, starts, start_tokens, target_tokens,
    embed_tokens, lm_head,
  ):
    h           = self.forward_blocks_train(
      ctx_kvs, t_len, starts, embed_tokens(start_tokens),
    )
    base_logits = lm_head(h)
    prev_tokens = torch.cat((start_tokens[:, None], target_tokens[:, :-1]), 1)
    m           = self.markov.features(h, embed_tokens(prev_tokens))
    return base_logits + self.markov.w2(m), self.conf_head(h, m, False)

  def forward_train(
    self, prefix_hiddens, starts, start_tokens, target_tokens,
    embed_tokens, lm_head,
  ):
    t_len   = len(prefix_hiddens[0])
    ctx_pos = torch.arange(t_len, device=starts.device)
    ctx_kvs = self.encode_context(prefix_hiddens, ctx_pos)
    return self.forward_train_blocks(
      ctx_kvs, t_len, starts, start_tokens, target_tokens,
      embed_tokens, lm_head,
    )

  def forward_train_prefixes(
    self, ctx_kvs, t_len, starts, prefix_tokens, span_lens, embed_tokens,
  ):
    device   = prefix_tokens.device
    ctx_pos  = torch.arange(t_len, device=device)
    lens_t   = torch.tensor(span_lens, dtype=torch.long, device=device)
    span_id  = torch.arange(len(span_lens), device=device).repeat_interleave(
      lens_t,
    )
    offs     = torch.cat([
      torch.arange(length, device=device) for length in span_lens
    ])
    starts_t = torch.tensor(starts, dtype=torch.long, device=device)
    pos      = (starts_t[span_id] + offs)[None]
    ctx_mask = ctx_pos[None, :] < starts_t[span_id][:, None]
    same     = span_id[:, None] == span_id[None, :]
    causal   = offs[:, None] >= offs[None, :]
    mask     = torch.cat((ctx_mask, same & causal), dim=1)[None, None]
    batch_kv = tuple((k[None], v[None]) for k, v in ctx_kvs)
    return self._forward_layers(
      embed_tokens(prefix_tokens)[None], pos, batch_kv, mask,
    ).squeeze(0)

  def rollout_logits(
    self, h, base_logits, last_tokens, embed_tokens, temperature,
  ):
    prev_tok = last_tokens
    tokens, m_steps, p_steps = [], [], []
    for k in range(self.block_size):
      bias, m_k        = self.markov.step(h[:, k], embed_tokens(prev_tok))
      prev_tok, step_p = sample_tokens(base_logits[:, k] + bias, temperature)
      tokens.append(prev_tok)
      m_steps.append(m_k)
      if step_p is not None:
        p_steps.append(step_p)
    probs = torch.stack(p_steps, dim=1) if p_steps else None
    return torch.stack(tokens, dim=1), torch.stack(m_steps, dim=1), probs

  @torch.inference_mode()
  def draft(
    self, ctx_kvs, ctx_lens, last_tokens, embed_tokens, lm_head, temperature,
  ):
    b     = last_tokens.size(0)
    c_max = ctx_kvs[0][0].size(1)
    if b > 1 and (ctx_lens != c_max).any():
      c_pos  = torch.arange(c_max, device=last_tokens.device)
      ctx_ok = c_pos[None, :] < ctx_lens[:, None]
      blk_ok = ctx_ok.new_ones((b, self.block_size + 1))
      mask   = torch.cat((ctx_ok, blk_ok), dim=1)[:, None, None, :]
    else:
      mask = None
    x    = self._pack_blocks(embed_tokens(last_tokens))
    offs = torch.arange(self.block_size + 1, device=x.device)
    pos  = ctx_lens[:, None] + offs[None, :]
    h    = self._forward_layers(x, pos, ctx_kvs, mask)[:, 1:]
    base = lm_head(h)
    tokens, m, probs = self.rollout_logits(
      h, base, last_tokens, embed_tokens, temperature,
    )
    return tokens.tolist(), self.conf_head(h, m, True), probs

  @torch.inference_mode()
  def verify_prefix(
    self, ctx_kvs, ctx_len, prefix_tokens, embed_tokens, lm_head,
  ):
    # prefix_tokens: 1D LongTensor [last_tok, tok_1, ..., tok_W] (W >= 1).
    w = prefix_tokens.numel() - 1
    assert w >= 1
    dev    = prefix_tokens.device
    pos    = torch.arange(ctx_len, ctx_len + w, device=dev)[None]
    ctx_ok = torch.ones((w, ctx_len), dtype=torch.bool, device=dev)
    causal = torch.tril(torch.ones((w, w), dtype=torch.bool, device=dev))
    mask   = torch.cat((ctx_ok, causal), dim=1)[None, None]
    h      = self._forward_layers(
      embed_tokens(prefix_tokens[:-1])[None], pos, ctx_kvs, mask,
    )[0]
    return self.verify_logits(
      h, prefix_tokens[1:], embed_tokens, lm_head,
    ).sigmoid()

  @torch.inference_mode()
  def evaluate_branches(
    self, ctx_kvs, ctx_len, last_tok, branches, embed_tokens, lm_head,
  ):
    max_nodes = self.params.dspark.prefix_window
    dev       = ctx_kvs[0][0].device
    trimmed   = [b[:max_nodes] for b in branches]
    tokens, parents, depths, paths = _build_prefix_trie(
      last_tok, trimmed, max_nodes + 1,
    )
    if len(tokens) <= 1:
      return (
        torch.zeros(len(branches), device=dev, dtype=torch.float32),
        [torch.empty(0, device=dev, dtype=torch.float32) for _ in branches],
      )
    tok_t = torch.tensor(tokens, dtype=torch.long, device=dev)
    pos_t = torch.tensor(depths, dtype=torch.long, device=dev) + ctx_len
    mask  = _trie_causal_mask(parents, ctx_len, dev)
    h     = self._forward_layers(
      embed_tokens(tok_t)[None], pos_t[None], ctx_kvs, mask,
    )[0]
    parent_idx = torch.tensor(parents[1:], dtype=torch.long, device=dev)
    v_logits   = self.verify_logits(
      h[parent_idx], tok_t[1:], embed_tokens, lm_head,
    )
    log_p    = F.logsigmoid(v_logits)
    probs    = v_logits.sigmoid()
    common_d = min(len(p) for p in paths)
    scores   = torch.zeros(len(branches), device=dev, dtype=torch.float32)
    b_probs  = []
    for i, path in enumerate(paths):
      if not path:
        b_probs.append(torch.empty(0, device=dev, dtype=torch.float32))
        continue
      e_idx = torch.tensor([n - 1 for n in path], dtype=torch.long, device=dev)
      b_probs.append(probs[e_idx])
      if common_d > 0:
        scores[i] = log_p[e_idx[:common_d]].sum()
    return scores, b_probs

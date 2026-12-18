import torch
from torch import nn

from .. import dspark
from ..l_locator import LLocator
from ..r_locator import RLocator

MixStart = LLocator
MixEnd = RLocator

def _build_prefix_trie(last_tok, branches, starts, can_extend):
  tokens = [last_tok]
  parents = [-1]
  depths = [0]
  children = [{}]
  min_rank = [len(branches)]
  best_l = [0]
  ext_l = [None]
  for rank, (branch, start, can_ext) in enumerate(
    zip(branches, starts, can_extend),
  ):
    if not branch:
      continue
    node = 0
    if rank < min_rank[0]:
      min_rank[0] = rank
      best_l[0] = start
    for depth, tok in enumerate(branch, start=1):
      nxt = children[node].get(tok)
      if nxt is None:
        nxt = len(tokens)
        children[node][tok] = nxt
        tokens.append(tok)
        parents.append(node)
        depths.append(depth)
        children.append({})
        min_rank.append(rank)
        best_l.append(start)
        ext_l.append(None)
      elif rank < min_rank[nxt]:
        min_rank[nxt] = rank
        best_l[nxt] = start
      node = nxt
    if can_ext and ext_l[node] is None:
      ext_l[node] = start
  return tokens, parents, depths, children, min_rank, best_l, ext_l

def _trie_anc_mask(parents, device):
  n = len(parents)
  anc = torch.zeros((n, n), dtype=torch.bool)
  for i, p in enumerate(parents):
    if p >= 0:
      anc[i] = anc[p]
    anc[i, i] = True
  return anc.to(device)

def _score_edges(h, lm_head, parent_idx, tok_targets, chunk=64):
  uniq_p, inv = parent_idx.unique(return_inverse=True)
  u = uniq_p.numel()
  out = torch.empty(
    tok_targets.numel(), dtype=torch.float32, device=h.device,
  )
  for s in range(0, u, chunk):
    e = min(s + chunk, u)
    logits = lm_head(h[uniq_p[s:e]]).float()
    lse = torch.logsumexp(logits, dim=-1)
    sel = (inv >= s) & (inv < e)
    if sel.any():
      row = inv[sel] - s
      out[sel] = (logits[row, tok_targets[sel]] - lse[row]).exp()
  return out

class MixDraft(dspark.Model):
  @torch.inference_mode()
  def verify_prefix(
    self, cache, block_table, ctx_len, prefix_tokens, embed_tokens, lm_head,
  ):
    inputs, targets = prefix_tokens[:-1], prefix_tokens[1:]
    num_steps = inputs.numel()
    assert num_steps >= 1

    dev = inputs.device
    pos = torch.arange(ctx_len, ctx_len + num_steps, device=dev)
    pctx = dspark.build_paged_ctx([block_table], [ctx_len], [num_steps], dev)
    h = self(embed_tokens(inputs), pos, cache, pctx, "causal")
    probs = lm_head(h).float().softmax(dim=-1)
    return probs.gather(-1, targets[:, None]).squeeze(-1)

  @torch.inference_mode()
  def score_trie(
    self, cache, block_table, ctx_len, tokens, parents, depths,
    embed_tokens, lm_head,
  ):
    dev = cache.k[0].device
    if len(tokens) <= 1:
      return torch.empty(0, device=dev, dtype=torch.float32)
    tok_t = torch.tensor(tokens, dtype=torch.long, device=dev)
    pos_t = torch.tensor(depths, dtype=torch.long, device=dev) + ctx_len
    anc = _trie_anc_mask(parents, dev)
    pctx = dspark.build_paged_ctx([block_table], [ctx_len], [len(tokens)], dev)
    h = self(embed_tokens(tok_t), pos_t, cache, pctx, anc)
    parent_idx = torch.tensor(parents[1:], dtype=torch.long, device=dev)
    return _score_edges(h, lm_head, parent_idx, tok_t[1:])

  @torch.inference_mode()
  def score_trie_batch(
    self, cache, block_tables, ctx_lens,
    list_tokens, list_parents, list_depths, embed_tokens, lm_head,
  ):
    if not list_tokens:
      return []
    dev = cache.k[0].device
    flat_tok, flat_pos, masks, p_idx, e_tok = [], [], [], [], []
    q_lens, edge_lens = [], []
    off = 0
    for clen, toks, pars, deps in zip(
      ctx_lens, list_tokens, list_parents, list_depths,
    ):
      n = len(toks)
      q_lens.append(n)
      edge_lens.append(n - 1)
      flat_tok.extend(toks)
      flat_pos.extend(d + clen for d in deps)
      masks.append(_trie_anc_mask(pars, dev))
      p_idx.extend(off + p for p in pars[1:])
      e_tok.extend(toks[1:])
      off += n

    tok_t = torch.tensor(flat_tok, dtype=torch.long, device=dev)
    pos_t = torch.tensor(flat_pos, dtype=torch.long, device=dev)
    pctx = dspark.build_paged_ctx(block_tables, ctx_lens, q_lens, dev)
    h = self(embed_tokens(tok_t), pos_t, cache, pctx, masks)
    p_t = torch.tensor(p_idx, dtype=torch.long, device=dev)
    e_t = torch.tensor(e_tok, dtype=torch.long, device=dev)
    probs = _score_edges(h, lm_head, p_t, e_t).tolist()
    res, pos = [], 0
    for m in edge_lens:
      res.append(probs[pos : pos + m])
      pos += m
    return res

class Mix(nn.Module):
  def __init__(self, params):
    super().__init__()
    self.params = params
    self.draft = MixDraft(self.params)
    self.start = MixStart(self.params)
    self.end = MixEnd(self.params)

  def load_components(self, dspark, start, end):
    pairs = ((self.draft, dspark), (self.start, start), (self.end, end))
    for mod, src in pairs:
      if src is not None:
        state = src.state_dict() if isinstance(src, nn.Module) else src
        mod.load_state_dict(state)
    return self

  def prepare(self):
    self.draft.prepare()
    self.start.prepare()
    self.end.prepare()

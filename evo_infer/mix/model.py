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
  anc = torch.zeros((n, n), dtype=torch.bool, device=device)
  for i, p in enumerate(parents):
    if p >= 0:
      anc[i] = anc[p]
    anc[i, i] = True
  return anc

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
    uniq_p, inv = parent_idx.unique(return_inverse=True)
    probs = lm_head(h[uniq_p]).float().softmax(dim=-1)
    return probs[inv, tok_t[1:]]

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

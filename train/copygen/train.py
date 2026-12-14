import torch
from torch.utils.data import Dataset

from evo_infer.copygen import SuffixMatcher
from ..utils.data import reply_spans

COPYGEN_DROPOUT = 0.1

def _match_len(tokens, s, gen, i, limit):
  k = 0
  while k < limit and tokens[s + k] == gen[i + k]:
    k += 1
  return k

def copygen_labels(row, max_candidates, min_copy):
  matcher = SuffixMatcher(())
  h_idx, matched, best_lens, first_lens, avails, rem_lens = (
    [], [], [], [], [], [],
  )
  for turn, start, _, end in reply_spans(row):
    matcher.add_context(turn["prompt_ids"])
    gen = turn["cot_ids"] + turn["output_ids"]
    for i, tok in enumerate(gen):
      pos = start + i
      if pos > 0:
        rem   = end - pos
        cands = matcher.candidates(max_candidates)
        best  = 0
        first, avail = 0, 0
        for s in cands:
          k = _match_len(matcher.tokens, s, gen, i, min(pos - s, rem))
          if k > best:
            best = k
          if not avail and matcher.tokens[s] == tok and pos - s >= min_copy:
            avail = pos - s
            first = k
        h_idx.append(pos - 1)
        matched.append(matcher.longest)
        best_lens.append(best)
        first_lens.append(first)
        avails.append(avail)
        rem_lens.append(rem)
      matcher.append(tok)
  if not h_idx:
    return None
  return {
    "h_idx":      h_idx,
    "matched":    matched,
    "best_lens":  best_lens,
    "first_lens": first_lens,
    "avails":     avails,
    "rem_lens":   rem_lens,
  }

class CopyGenDataset(Dataset):
  def __init__(self, items, max_candidates, min_copy):
    self.items          = items
    self.max_candidates = max_candidates
    self.min_copy       = min_copy

  def __len__(self):
    return len(self.items)

  def __getitem__(self, idx):
    row, source = self.items[idx]
    item        = copygen_labels(row, self.max_candidates, self.min_copy)
    if item is None:
      return None
    if isinstance(source, tuple):
      kind, path = source
      raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
      h   = raw[-1] if kind == "layer63" else raw
    else:
      kind = "final"
      h    = (
        source if torch.is_tensor(source)
        else torch.load(
          source, map_location="cpu", weights_only=True, mmap=True,
        )
      )
    item["hidden"] = h[item["h_idx"]].clone()
    item["kind"]   = kind
    return item

def copygen_loss(heads, hidden, item):
  dev = hidden.device
  m   = torch.tensor(item["matched"], dtype=torch.long, device=dev)
  l   = torch.tensor(item["best_lens"], dtype=torch.long, device=dev)
  return heads.loss(hidden, m, l)

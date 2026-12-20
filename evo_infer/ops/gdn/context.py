from dataclasses import dataclass, replace
from itertools import accumulate

import torch

from .chunk_gdn import build_gdn_chunks
from .gdn_decode import FUSED_GDN_MAX_Q

@dataclass(slots=True)
class GDNContext:
  spans  : list[tuple[int, int]]
  offsets: torch.Tensor
  ids    : torch.Tensor
  out_ids: torch.Tensor
  max_len: int
  chunks : tuple | None = None
  parts  : tuple | None = None

  @classmethod
  def build(cls, lens, ids, device, out_ids=None, *, split=False):
    offsets = list(accumulate(lens, initial=0))
    spans   = list(zip(offsets, offsets[1:]))
    max_len = max(lens)
    ids_t   = torch.tensor(ids, dtype=torch.int32, device=device)
    out_t   = (
      ids_t if out_ids is None
      else torch.tensor(out_ids, dtype=torch.int32, device=device)
    )
    g = cls(
      spans=spans,
      offsets=torch.tensor(offsets, dtype=torch.int32, device=device),
      ids=ids_t,
      out_ids=out_t,
      max_len=max_len,
    )
    if max_len <= FUSED_GDN_MAX_Q:
      return g
    if not split or min(lens) > FUSED_GDN_MAX_Q:
      g.chunks = build_gdn_chunks(spans, device)
      return g

    rows = [i for i, n in enumerate(lens) if n > FUSED_GDN_MAX_Q]
    def take(x):
      return [x[i] for i in rows] if x is not None else None

    large = cls.build(take(lens), take(ids), device, take(out_ids))
    masked = list(ids)
    for i in rows:
      masked[i] = -1
    small = replace(
      g,
      ids=ids_t.new_tensor(masked),
      max_len=max(n for n in lens if n <= FUSED_GDN_MAX_Q),
    )
    lo, hi = rows[0], rows[-1]
    if hi - lo + 1 == len(rows):
      ix = slice(spans[lo][0], spans[hi][1])
    else:
      ix = torch.tensor(
        [t for i in rows for t in range(*spans[i])],
        dtype=torch.long, device=device,
      )
    g.parts = (small, large, ix)
    return g

from dataclasses import dataclass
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

  @classmethod
  def build(cls, lens, ids, device, out_ids=None):
    offsets = list(accumulate(lens, initial=0))
    spans   = list(zip(offsets, offsets[1:]))
    max_len = max(lens)
    chunks  = (
      build_gdn_chunks(spans, device)
      if max_len > FUSED_GDN_MAX_Q else None
    )
    ids_t = torch.tensor(ids, dtype=torch.int32, device=device)
    out_t = (
      ids_t if out_ids is None
      else torch.tensor(out_ids, dtype=torch.int32, device=device)
    )
    return cls(
      spans=spans,
      offsets=torch.tensor(offsets, dtype=torch.int32, device=device),
      ids=ids_t,
      out_ids=out_t,
      max_len=max_len,
      chunks=chunks,
    )

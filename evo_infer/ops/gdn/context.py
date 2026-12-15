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
  max_len: int
  chunks : tuple | None = None

  @classmethod
  def build(cls, lens, ids, device):
    offsets = list(accumulate(lens, initial=0))
    spans   = list(zip(offsets, offsets[1:]))
    max_len = max(lens)
    chunks  = (
      build_gdn_chunks(spans, device)
      if max_len > FUSED_GDN_MAX_Q else None
    )
    return cls(
      spans=spans,
      offsets=torch.tensor(offsets, dtype=torch.int32, device=device),
      ids=torch.tensor(ids, dtype=torch.int32, device=device),
      max_len=max_len,
      chunks=chunks,
    )

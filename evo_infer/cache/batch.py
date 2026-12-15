from dataclasses import dataclass
from itertools import accumulate

import torch

from ..ops.attention.paged_attn import plan_attention
from ..ops.gdn.chunk_gdn import build_gdn_chunks
from ..ops.gdn.gdn_decode import FUSED_GDN_MAX_Q

def _tensor(values, dtype, device):
  return torch.tensor(values, dtype=dtype, device=device)

@dataclass(slots=True)
class GDNBatch:
  spans  : list[tuple[int, int]]
  offsets: torch.Tensor
  ids    : torch.Tensor
  max_len: int
  chunks : tuple | None = None

  @classmethod
  def build(cls, q_lens, gdn_ids, device):
    offsets = list(accumulate(q_lens, initial=0))
    spans   = list(zip(offsets, offsets[1:]))
    max_len = max(q_lens)
    chunks  = (
      build_gdn_chunks(spans, device)
      if max_len > FUSED_GDN_MAX_Q else None
    )
    return cls(
      spans=spans,
      offsets=_tensor(offsets, torch.int32, device),
      ids=_tensor(gdn_ids, torch.int32, device),
      max_len=max_len,
      chunks=chunks,
    )

@dataclass(slots=True)
class Batch:
  input_ids    : torch.Tensor
  positions    : torch.Tensor
  kv_slots     : torch.Tensor
  is_prefill   : bool
  need_selected: bool
  gdn          : GDNBatch
  attn_plan    : tuple
  gdn_trace    : list | None = None

  @classmethod
  def build(cls, seqs, params, is_prefill, need_selected):
    device     = params.runtime.device
    block_size = params.cache.block_size
    input_ids, positions, kv_slots = [], [], []
    q_lens, kv_lens = [], []
    for seq in seqs:
      start = seq.num_cached_tokens
      end   = start + seq.num_scheduled_tokens
      input_ids.extend(seq.tokens[start:end])
      positions.extend(range(start, end))
      for pos in range(start, end):
        page, offset = divmod(pos, block_size)
        kv_slots.append(seq.block_table[page] * block_size + offset)
      q_lens.append(seq.num_scheduled_tokens)
      kv_lens.append(end)

    gdn = GDNBatch.build(q_lens, [seq.gdn for seq in seqs], device)
    attn_plan = plan_attention(
      gdn.offsets, kv_lens, [seq.block_table for seq in seqs],
      gdn.max_len, is_prefill and q_lens == kv_lens, params,
    )
    gdn_trace = (
      [None] * params.model.num_layers
      if not is_prefill and gdn.max_len > 1 else None
    )
    return cls(
      input_ids=_tensor(input_ids, torch.long, device),
      positions=_tensor(positions, torch.long, device),
      kv_slots=_tensor(kv_slots, torch.long, device),
      is_prefill=is_prefill, need_selected=need_selected,
      gdn=gdn, attn_plan=attn_plan, gdn_trace=gdn_trace,
    )

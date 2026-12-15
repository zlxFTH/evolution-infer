from dataclasses import dataclass
from itertools import accumulate

import torch

from ..ops.attention.paged_attn import plan_attention
from ..ops.gdn.chunk_gdn import build_gdn_chunks
from ..ops.gdn.gdn_decode import FUSED_GDN_MAX_Q

def _tensor(values, dtype, device):
  return torch.tensor(values, dtype=dtype, device=device)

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
      offsets=_tensor(offsets, torch.int32, device),
      ids=_tensor(ids, torch.int32, device),
      max_len=max_len,
      chunks=chunks,
    )

@dataclass(slots=True)
class ForwardContext:
  tokens     : torch.Tensor
  positions  : torch.Tensor
  kv_slots   : torch.Tensor
  need_hidden: bool
  gdn        : GDNContext
  attn_plan  : tuple
  gdn_trace  : list | None = None

  @classmethod
  def build(cls, seqs, params, is_prefill, need_hidden):
    device     = params.runtime.device
    block_size = params.cache.block_size
    tokens, positions, kv_slots = [], [], []
    q_lens, kv_lens = [], []
    for seq in seqs:
      start = seq.num_cached_tokens
      end   = start + seq.num_scheduled_tokens
      tokens.extend(seq.tokens[start:end])
      positions.extend(range(start, end))
      for pos in range(start, end):
        page, offset = divmod(pos, block_size)
        kv_slots.append(seq.block_table[page] * block_size + offset)
      q_lens.append(seq.num_scheduled_tokens)
      kv_lens.append(end)

    gdn = GDNContext.build(q_lens, [seq.gdn for seq in seqs], device)
    attn_plan = plan_attention(
      gdn.offsets, kv_lens, [seq.block_table for seq in seqs],
      gdn.max_len, is_prefill and q_lens == kv_lens, params,
    )
    gdn_trace = (
      [None] * params.model.num_layers
      if not is_prefill and gdn.max_len > 1 else None
    )
    return cls(
      tokens=_tensor(tokens, torch.long, device),
      positions=_tensor(positions, torch.long, device),
      kv_slots=_tensor(kv_slots, torch.long, device),
      need_hidden=need_hidden, gdn=gdn, attn_plan=attn_plan,
      gdn_trace=gdn_trace,
    )

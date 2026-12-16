from dataclasses import dataclass
from itertools import accumulate

import torch

from ..ops.attention.paged_attn import plan_attention
from ..ops.gdn import GDNContext

@dataclass(slots=True)
class ForwardContext:
  tokens              : torch.Tensor
  positions           : torch.Tensor
  kv_slots            : torch.Tensor
  need_selected_hidden: bool
  gdn                 : GDNContext
  attn_plan           : tuple
  gdn_trace           : list | None = None

  @classmethod
  def build(cls, list_seq, params, is_prefill, need_selected_hidden):
    device     = params.runtime.device
    block_size = params.cache.block_size
    tokens, positions, kv_slots = [], [], []
    seq_lens, ctx_lens, gdn_ids, block_tables = [], [], [], []
    for seq in list_seq:
      start = seq.num_cached_tokens
      end   = start + seq.num_scheduled_tokens
      tokens.extend(seq.tokens[start:end])
      positions.extend(range(start, end))
      for pos in range(start, end):
        block_idx, offset = divmod(pos, block_size)
        kv_slots.append(seq.block_table[block_idx] * block_size + offset)
      seq_lens.append(seq.num_scheduled_tokens)
      ctx_lens.append(end)
      gdn_ids.append(seq.gdn)
      block_tables.append(seq.block_table)

    meta        = torch.tensor(
      (tokens, positions, kv_slots), dtype=torch.long, device=device,
    )
    seq_offsets = torch.tensor(
      list(accumulate(seq_lens, initial=0)), dtype=torch.int32,
    )
    gdn         = GDNContext.build(seq_lens, gdn_ids, device)
    attn_plan   = plan_attention(
      seq_offsets, ctx_lens, block_tables, gdn.max_len, is_prefill, params,
    )
    need_trace  = not is_prefill and gdn.max_len > 1
    gdn_trace   = [None] * params.model.num_layers if need_trace else None
    return cls(
      tokens=meta[0], positions=meta[1], kv_slots=meta[2],
      need_selected_hidden=need_selected_hidden, gdn=gdn, attn_plan=attn_plan,
      gdn_trace=gdn_trace,
    )

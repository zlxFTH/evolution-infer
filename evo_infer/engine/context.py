from dataclasses import dataclass
from itertools import accumulate

import torch

from ..ops.attention.paged_attn import plan_attention
from ..ops.gdn import GDNContext

def _tensor(values, dtype, device):
  return torch.tensor(values, dtype=dtype, device=device)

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
    q_lens, kv_lens = [], []
    for seq in list_seq:
      start = seq.num_cached_tokens
      end   = start + seq.num_scheduled_tokens
      tokens.extend(seq.tokens[start:end])
      positions.extend(range(start, end))
      for pos in range(start, end):
        page, offset = divmod(pos, block_size)
        kv_slots.append(seq.block_table[page] * block_size + offset)
      q_lens.append(seq.num_scheduled_tokens)
      kv_lens.append(end)

    q_offsets_cpu = torch.tensor(
      list(accumulate(q_lens, initial=0)), dtype=torch.int32,
    )
    gdn = GDNContext.build(q_lens, [seq.gdn for seq in list_seq], device)
    attn_plan = plan_attention(
      q_offsets_cpu, kv_lens, [seq.block_table for seq in list_seq],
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
      need_selected_hidden=need_selected_hidden, gdn=gdn, attn_plan=attn_plan,
      gdn_trace=gdn_trace,
    )

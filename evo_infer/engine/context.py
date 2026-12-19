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
  def build(
    cls, list_seq, params, is_prefill, need_selected_hidden, out_gdn_ids=None,
  ):
    device     = params.runtime.device
    block_size = params.cache.block_size
    tokens, positions = [], []
    seq_lens, ctx_lens, gdn_ids, block_tables = [], [], [], []
    for seq in list_seq:
      start = seq.num_cached_tokens
      end   = start + seq.num_scheduled_tokens
      tokens.extend(seq.tokens[start:end])
      positions.extend(range(start, end))
      seq_lens.append(seq.num_scheduled_tokens)
      ctx_lens.append(end)
      gdn_ids.append(seq.gdn)
      block_tables.append(seq.block_table)

    meta = torch.tensor((tokens, positions), dtype=torch.long, device=device)
    tok_t, pos_t = meta[0], meta[1]
    bt_lens = [len(bt) for bt in block_tables]
    bt_off = list(accumulate(bt_lens, initial=0))[:-1]
    bt_flat = torch.tensor(
      [b for bt in block_tables for b in bt], dtype=torch.long, device=device,
    )
    seq_bt_off = torch.repeat_interleave(
      torch.tensor(bt_off, dtype=torch.long, device=device),
      torch.tensor(seq_lens, dtype=torch.long, device=device),
    )
    kv_slots = (
      bt_flat[seq_bt_off + (pos_t // block_size)] * block_size
      + (pos_t % block_size)
    )
    seq_offsets = torch.tensor(
      list(accumulate(seq_lens, initial=0)), dtype=torch.int32,
    )
    gdn         = GDNContext.build(seq_lens, gdn_ids, device, out_gdn_ids)
    attn_plan   = plan_attention(
      seq_offsets, ctx_lens, block_tables, gdn.max_len, is_prefill, params,
    )
    need_trace  = not is_prefill and gdn.max_len > 1
    gdn_trace   = [None] * params.model.num_layers if need_trace else None
    return cls(
      tokens=tok_t, positions=pos_t, kv_slots=kv_slots,
      need_selected_hidden=need_selected_hidden, gdn=gdn, attn_plan=attn_plan,
      gdn_trace=gdn_trace,
    )

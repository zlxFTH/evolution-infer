from dataclasses import dataclass
from itertools import accumulate

import torch

from ..ops.attention.paged_attn import plan_attention
from ..ops.gdn import GDNContext

@dataclass(slots=True)
class Shadow:
  draft  : list
  primary: bool
  table  : list
  slot   : int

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
    rows = ((seq, seq.block_table, None) for seq in list_seq)
    return cls._pack(
      rows, params, is_prefill, need_selected_hidden, out_gdn_ids,
    )

  @classmethod
  def verify(cls, seqs, extras, pairs, blocks, alt_gdn):
    rows, out_ids, shadows = [], [], {}
    for seq in seqs:
      draft = extras.get(seq.id, ())
      if draft:
        blocks.resize(seq.block_table, seq.num_tokens + len(draft))
      rows.append((seq, seq.block_table, draft))
      out_ids.append(alt_gdn(seq.gdn) if draft else seq.gdn)
      if pairs and seq.id in pairs:
        # Adjacent siblings keep the winning replay spans in FIFO order.
        ds, primary = pairs[seq.id]
        table, slot = blocks.borrow_shadow(seq, len(ds))
        shadows[seq.id] = Shadow(ds, primary, table, slot)
        rows.append((seq, table, ds))
        out_ids.append(slot)
    return rows, out_ids, shadows

  @classmethod
  def _pack(cls, rows, params, is_prefill, need_selected_hidden, out_gdn_ids):
    device     = params.runtime.device
    block_size = params.cache.block_size
    tokens, positions = [], []
    seq_lens, ctx_lens, gdn_ids, block_tables = [], [], [], []
    for seq, table, draft in rows:
      start = seq.num_cached_tokens
      if draft is None:
        end = start + seq.num_scheduled_tokens
        tokens.extend(seq.tokens[start:end])
      else:
        end = start + 1 + len(draft)
        tokens.append(seq.tokens[-1])
        tokens.extend(draft)
      positions.extend(range(start, end))
      seq_lens.append(end - start)
      ctx_lens.append(end)
      gdn_ids.append(seq.gdn)
      block_tables.append(table)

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
      output_size=len(tokens),
    )
    kv_slots = (
      bt_flat[seq_bt_off + (pos_t // block_size)] * block_size
      + (pos_t % block_size)
    )
    seq_offsets = torch.tensor(
      list(accumulate(seq_lens, initial=0)), dtype=torch.int32,
    )
    gdn         = GDNContext.build(
      seq_lens, gdn_ids, device, out_gdn_ids, split=not is_prefill,
    )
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

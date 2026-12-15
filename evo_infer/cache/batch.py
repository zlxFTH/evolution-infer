from dataclasses import InitVar, dataclass, field
from itertools import accumulate

import torch

from ..ops.attention.paged_attn import plan_attention
from ..ops.gdn.chunk_gdn import build_gdn_chunks
from ..ops.gdn.gdn_decode import FUSED_GDN_MAX_Q
from ..params import Params

@dataclass(slots=True, kw_only=True)
class Batch:
  device: InitVar[torch.device]
  params: InitVar[Params | None]

  # Input
  input_ids : torch.Tensor | None = None
  positions : torch.Tensor | None = None
  is_prefill: bool                = False

  # Sequence
  q_lens     : list[int]
  q_offsets  : list[int]    = field(init=False)
  q_offsets_t: torch.Tensor = field(init=False)
  max_q_len  : int          = field(init=False)

  # Attention
  kv_lens     : list[int] | None       = None
  kv_slots    : torch.Tensor | None    = None
  block_tables: list[list[int]] | None = None
  attn_plan   : tuple | None           = field(init=False, default=None)

  # GDN
  gdn_ids   : list[int]
  gdn_ids_t : torch.Tensor = field(init=False)
  gdn_chunks: tuple | None = field(init=False, default=None)
  gdn_trace : list | None  = field(init=False, default=None)

  need_selected: bool = False

  def __post_init__(self, device, params):
    self.q_offsets   = list(accumulate(self.q_lens, initial=0))
    self.max_q_len   = max(self.q_lens)
    self.q_offsets_t = torch.tensor(
      self.q_offsets, dtype=torch.int32, device=device,
    )
    self.gdn_ids_t = torch.tensor(
      self.gdn_ids, dtype=torch.int32, device=device,
    )
    if self.q_offsets_t.is_cuda and self.max_q_len > FUSED_GDN_MAX_Q:
      self.gdn_chunks = build_gdn_chunks(self.q_offsets, device)
    if params is not None and params.model.num_full_layers:
      self.attn_plan = plan_attention(self, params)

  @classmethod
  def from_seqs(cls, seqs, params, is_prefill, need_selected):
    device     = params.runtime.device
    block_size = params.cache.block_size
    input_ids, positions, kv_slots = [], [], []
    q_lens, kv_lens = [], []
    for seq in seqs:
      start = seq.num_cached_tokens
      end   = start + seq.num_scheduled_tokens
      input_ids.extend(seq.token_ids[start:end])
      positions.extend(range(start, end))
      for pos in range(start, end):
        page, offset = divmod(pos, block_size)
        kv_slots.append(seq.block_table[page] * block_size + offset)
      q_lens.append(seq.num_scheduled_tokens)
      kv_lens.append(end)

    batch = cls(
      device=device, params=params, is_prefill=is_prefill,
      input_ids=torch.tensor(input_ids, dtype=torch.long, device=device),
      positions=torch.tensor(positions, dtype=torch.long, device=device),
      q_lens=q_lens, kv_lens=kv_lens,
      kv_slots=torch.tensor(kv_slots, dtype=torch.long, device=device),
      block_tables=[seq.block_table for seq in seqs],
      gdn_ids=[seq.gdn_id for seq in seqs],
      need_selected=need_selected,
    )
    # Only verification may need to replay a partially accepted draft.
    if not is_prefill and batch.max_q_len > 1:
      batch.gdn_trace = [None] * params.model.num_layers
    return batch

  @classmethod
  def single(cls, input_ids, params):
    length     = input_ids.numel()
    block_size = params.cache.block_size
    pages      = (length + block_size - 1) // block_size
    positions  = torch.arange(length, device=input_ids.device)
    return cls(
      device=input_ids.device, params=params, is_prefill=True,
      input_ids=input_ids, positions=positions, q_lens=[length],
      kv_lens=[length], kv_slots=positions, block_tables=[list(range(pages))],
      gdn_ids=[0], need_selected=True,
    )

  @classmethod
  def gdn_only(cls, q_lens, gdn_ids, device):
    return cls(device=device, params=None, q_lens=q_lens, gdn_ids=gdn_ids)

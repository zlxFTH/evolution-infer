from dataclasses import dataclass

import torch

from .context import ForwardContext
from ..ops.attention.paged_attn import make_decode_graph_wrapper, paged_meta
from ..ops.gdn import GDNContext

@dataclass(slots=True)
class _GraphBucket:
  graph      : torch.cuda.CUDAGraph
  meta_gpu   : torch.Tensor
  meta_cpu   : torch.Tensor
  gdn_ids_gpu: torch.Tensor
  gdn_ids_cpu: torch.Tensor
  gdn_offsets: torch.Tensor
  wrapper     : object
  logits_out  : torch.Tensor
  final_out   : torch.Tensor
  selected_out: tuple

class DecodeGraphRunner:
  def __init__(self, model, cache, params, need_selected_hidden=False):
    self.params               = params
    self.block_size           = params.cache.block_size
    self.need_selected_hidden = need_selected_hidden
    max_seqs        = params.scheduler.max_seqs
    buckets = sorted(
      {b for b in (1, 2, 4, 8, 16) if b <= max_seqs} | {max_seqs},
    )
    pool    = torch.cuda.graph_pool_handle()

    self.buckets = {}
    for b in reversed(buckets):
      self.buckets[b] = self._capture(b, model, cache, pool)
    self.sizes = buckets

  def _capture(self, b, model, cache, pool):
    dev        = self.params.runtime.device
    dtype      = self.params.runtime.dtype
    m          = self.params.model
    block_size = self.block_size
    max_pages  = (
      (self.params.runtime.max_tot_tokens + block_size - 1) // block_size
    )

    meta_gpu    = torch.empty((3, b), dtype=torch.long, device=dev)
    meta_cpu    = torch.empty((3, b), dtype=torch.long, pin_memory=True)
    gdn_ids_gpu = torch.full((b,), -1, dtype=torch.int32, device=dev)
    gdn_ids_cpu = torch.full((b,), -1, dtype=torch.int32, pin_memory=True)
    gdn_offsets = torch.arange(b + 1, dtype=torch.int32, device=dev)

    meta_gpu[0].zero_()
    meta_gpu[1].zero_()
    meta_gpu[2].fill_(-1)

    indptr_buf  = torch.empty(b + 1, dtype=torch.int32, device=dev)
    indices_buf = torch.empty(b * max_pages, dtype=torch.int32, device=dev)
    last_buf    = torch.empty(b, dtype=torch.int32, device=dev)
    wrapper     = make_decode_graph_wrapper(
      dev, indptr_buf, indices_buf, last_buf,
    )
    wrapper.plan(
      torch.arange(b + 1, dtype=torch.int32),
      torch.zeros(b, dtype=torch.int32),
      torch.ones(b, dtype=torch.int32),
      m.num_heads, m.num_kv_heads, m.head_dim, block_size,
      q_data_type=dtype, kv_data_type=dtype,
    )

    gdn = GDNContext(
      spans=[(i, i + 1) for i in range(b)],
      offsets=gdn_offsets,
      ids=gdn_ids_gpu,
      out_ids=gdn_ids_gpu,
      max_len=1,
    )
    ctx = ForwardContext(
      tokens=meta_gpu[0], positions=meta_gpu[1], kv_slots=meta_gpu[2],
      need_selected_hidden=self.need_selected_hidden,
      gdn=gdn, attn_plan=("paged", wrapper),
    )

    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
      for _ in range(3):
        logits_out, final_out, selected_out = model(ctx, cache, last_only=True)
    torch.cuda.current_stream(dev).wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
      logits_out, final_out, selected_out = model(ctx, cache, last_only=True)

    return _GraphBucket(
      graph=graph, meta_gpu=meta_gpu, meta_cpu=meta_cpu,
      gdn_ids_gpu=gdn_ids_gpu, gdn_ids_cpu=gdn_ids_cpu,
      gdn_offsets=gdn_offsets, wrapper=wrapper, logits_out=logits_out,
      final_out=final_out, selected_out=selected_out,
    )

  def run(self, list_seq, return_full=False):
    n = len(list_seq)
    b = next(size for size in self.sizes if size >= n)
    bucket     = self.buckets[b]
    block_size = self.block_size
    m          = self.params.model
    dtype      = self.params.runtime.dtype

    meta_cpu = bucket.meta_cpu
    gdn_cpu  = bucket.gdn_ids_cpu
    block_tables, kv_lens = [], []
    for i, seq in enumerate(list_seq):
      pos          = seq.num_cached_tokens
      page, offset = divmod(pos, block_size)
      meta_cpu[0, i] = seq.tokens[pos]
      meta_cpu[1, i] = pos
      meta_cpu[2, i] = seq.block_table[page] * block_size + offset
      gdn_cpu[i]     = seq.gdn
      block_tables.append(seq.block_table)
      kv_lens.append(pos + 1)

    if n < b:
      meta_cpu[0, n:].zero_()
      meta_cpu[1, n:].zero_()
      meta_cpu[2, n:].fill_(-1)
      gdn_cpu[n:].fill_(-1)
      block_tables.extend(([0],) * (b - n))
      kv_lens.extend((1,) * (b - n))

    bucket.meta_gpu.copy_(meta_cpu, non_blocking=True)
    bucket.gdn_ids_gpu.copy_(gdn_cpu, non_blocking=True)
    indptr, indices, last_len = paged_meta(block_tables, kv_lens, block_size)
    bucket.wrapper.plan(
      indptr, indices, last_len, m.num_heads, m.num_kv_heads, m.head_dim,
      block_size, q_data_type=dtype, kv_data_type=dtype,
    )
    bucket.graph.replay()
    if not return_full:
      return bucket.logits_out[:n]
    gdn = GDNContext(
      spans=[(i, i + 1) for i in range(n)],
      offsets=bucket.gdn_offsets[:n + 1],
      ids=bucket.gdn_ids_gpu[:n],
      out_ids=bucket.gdn_ids_gpu[:n],
      max_len=1,
    )
    ctx = ForwardContext(
      tokens=bucket.meta_gpu[0, :n],
      positions=bucket.meta_gpu[1, :n],
      kv_slots=bucket.meta_gpu[2, :n],
      need_selected_hidden=self.need_selected_hidden,
      gdn=gdn,
      attn_plan=(),
    )
    return (
      bucket.logits_out[:n],
      bucket.final_out[:n].clone(),
      tuple(h[:n] for h in bucket.selected_out),
      ctx,
    )

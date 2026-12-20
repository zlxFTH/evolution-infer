from dataclasses import dataclass
from math import prod

import torch
from torch.nn.functional import linear
from torch.overrides import TorchFunctionMode

from .context import ForwardContext
from ..ops.attention.paged_attn import _workspace, paged_meta
from ..ops.gdn import GDNContext
from ..ops.gdn.gdn_decode import FUSED_GDN_MAX_Q
from ..ops.linear_lt import (
  PLAN_PATH, SHAPES, WORK_BYTES, LtPlans, compatible, projections,
)

# Prewarm common totals. Rounding T up can change BF16 GEMM reductions.
VERIFY_BUCKETS = (16, 24, 32, 48, 64, 80, 96, 112, 128, 144)

def _short_limit(params, n):
  # FlashInfer 0.7.3 FA2, D=256: eager uses CTA16 when the integer mean
  # packed query length is <= 16, CTA64 otherwise.
  m = params.model
  group = m.num_heads // m.num_kv_heads
  return min(VERIFY_BUCKETS[-1], (17 * n - 1) // group)

def _graph_kind(params, total, n):
  if total == n:
    return 'decode'
  return 'short' if total <= _short_limit(params, n) else 'paged'

def _trace_shape(m):
  pitch = m.conv_dim + m.v_dim + 2 * m.num_linear_v_heads
  return m.num_gdn_layers, VERIFY_BUCKETS[-1], pitch

class _TraceProjections(TorchFunctionMode):
  # Only active during warmup and capture. LinearAttention still splits and
  # registers its own views; replay reads the gates beyond each QKV view.
  def __init__(self, model, params):
    rt = params.runtime
    slab = torch.empty(
      _trace_shape(params.model), device=rt.device, dtype=rt.dtype,
    )
    weights = (
      layer.linear_attn.in_proj.weight
      for layer in model.model.layers if not layer.is_full
    )
    self.outputs = dict(zip(weights, slab, strict=True))
    self.lt = LtPlans(PLAN_PATH, slab.device)
    self.names = {}
    if self.lt:
      self.work = torch.empty(
        WORK_BYTES, device=slab.device, dtype=torch.uint8,
      )
      self.names = {
        p.weight: name for name, p in projections(model)
        if p.bias is None and compatible(p.weight, slab.device)
        and p.weight.shape == SHAPES[name]
      }

  def try_lt(self, x, weight, dst=None):
    name = self.names.get(weight)
    if name is None or not compatible(x, weight.device):
      return None
    m, k = x.shape
    idx = self.lt.get(name, m)
    if idx is None or k != weight.size(1):
      return None
    out = dst[:m] if dst is not None else x.new_empty((m, weight.size(0)))
    return self.lt.run(idx, self.work, out, x, weight)

  def __torch_function__(self, func, types, args=(), kwargs=None):
    if func is linear and len(args) >= 2:
      bias = args[2] if len(args) > 2 else (kwargs or {}).get('bias')
      if bias is not None:
        return func(*args, **(kwargs or {}))
      x, weight = args[:2]
      dst = self.outputs.get(weight)
      out = self.try_lt(x, weight, dst)
      if out is not None:
        return out
      if dst is not None:
        return torch.mm(x, weight.T, out=dst[:x.size(0)])
    return func(*args, **(kwargs or {}))

@dataclass(slots=True)
class _GraphBucket:
  graph    : torch.cuda.CUDAGraph
  final    : torch.Tensor
  selected : tuple
  gdn_trace: list | None

class SmallTVerifyGraphRunner:
  """Join replay and draft consumers before reusing the shared buffers."""

  @staticmethod
  def reserve_bytes(params):
    # Each wrapper needs 8 MiB of integer workspace plus KV metadata.
    m = params.model
    rows = VERIFY_BUCKETS[-1]
    hidden = (1 + len(m.selected_hidden_layers)) * m.hidden_size
    elems = prod(_trace_shape(m)) + hidden * rows
    lt_bytes = WORK_BYTES if PLAN_PATH.is_file() else 0
    return elems * params.runtime.dtype.itemsize + (18 << 20) + lt_bytes

  @torch.inference_mode()
  def __init__(self, model, cache, params):
    import flashinfer

    self.model  = model
    self.cache  = cache
    self.params = params
    dev = params.runtime.device
    b   = params.scheduler.max_seqs
    cap = VERIFY_BUCKETS[-1]
    bs  = params.cache.block_size
    pages = (params.runtime.max_tot_tokens + bs - 1) // bs
    short_cap = _short_limit(params, b)

    self.meta_cpu = torch.zeros((3, cap), dtype=torch.long, pin_memory=True)
    self.meta_cpu[2].fill_(-1)
    self.ids_cpu = torch.full((2, b), -1, dtype=torch.int32, pin_memory=True)
    self.qo_cpu = torch.zeros(
      max(b, short_cap) + 1, dtype=torch.int32, pin_memory=True,
    )
    self.meta_gpu = self.meta_cpu.to(dev)
    self.ids_gpu  = self.ids_cpu.to(dev)
    self.qo_gpu   = torch.empty_like(self.qo_cpu, device=dev)
    self.meta = self.meta_cpu.numpy()
    self.ids  = self.ids_cpu.numpy()
    self.qo   = self.qo_cpu.numpy()

    def buffer(n):
      return torch.empty(n, dtype=torch.int32, device=dev)

    # Graph FA2 sizes its tile from (row capacity - batch + 1) * group.
    # Give the short plan one slot per possible row. Extra slots have zero
    # queries, so they contribute neither query tiles nor KV splits.
    self.plans = {}
    for kind, rows, slots in (
      ('paged', cap, b), ('short', short_cap, short_cap),
    ):
      wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _workspace(dev), 'NHD', use_cuda_graph=True,
        qo_indptr_buf=self.qo_gpu[:slots + 1],
        paged_kv_indptr_buf=buffer(slots + 1),
        paged_kv_indices_buf=buffer(b * pages + slots - b),
        paged_kv_last_page_len_buf=buffer(slots),
        max_total_num_rows=rows,
      )
      self.plans[kind] = wrapper, slots
    # Tensor-core decode is FA2 with one query per sequence and no mask.
    self.plans['decode'] = self.plans['short']

    self.projections = _TraceProjections(model, params)
    m = params.model
    self.outputs = torch.empty(
      (1 + len(m.selected_hidden_layers), cap, m.hidden_size),
      dtype=params.runtime.dtype, device=dev,
    )
    self.pool   = torch.cuda.graph_pool_handle()
    self.stream = torch.cuda.Stream(device=dev)
    cur = torch.cuda.current_stream(dev)
    self.stream.wait_stream(cur)
    self.buckets = {}
    keys = {}
    for n in range(1, b + 1):
      limit = min(cap, n * FUSED_GDN_MAX_Q)
      for t in range(n + 1, limit + 1):
        keys[t, _graph_kind(params, t, n)] = n
    with torch.cuda.stream(self.stream):
      for (size, kind), n in sorted(keys.items(), reverse=True):
        # Negative slots keep warmup from writing to the caller's cache.
        offsets = [i * size // n for i in range(n + 1)]
        spans = list(zip(offsets, offsets[1:]))
        self.qo[:n + 1] = offsets
        lengths = [e - s for s, e in spans]
        tables = [[0] * ((q + bs - 1) // bs) for q in lengths]
        self._plan(kind, tables, lengths)
        warm = size in VERIFY_BUCKETS or size == short_cap
        self._capture(size, kind, spans, warmup=warm)
    cur.wait_stream(self.stream)

  def _plan(self, kind, tables, lengths):
    m     = self.params.model
    bs    = self.params.cache.block_size
    dtype = self.params.runtime.dtype
    wrapper, slots = self.plans[kind]
    n = len(tables)
    if n < slots:
      self.qo[n + 1:slots + 1] = self.qo[n]
      tables.extend([[0]] * (slots - n))
      lengths.extend([1] * (slots - n))
    wrapper.plan(
      self.qo_cpu[:slots + 1], *paged_meta(tables, lengths, bs),
      m.num_heads, m.num_kv_heads, m.head_dim, bs,
      causal=kind != 'decode', q_data_type=dtype, kv_data_type=dtype,
    )

  def _context(self, total, spans, max_q, kind, trace):
    n = len(spans)
    gdn = GDNContext(
      spans=spans, offsets=self.qo_gpu[:n + 1], max_len=max_q,
      ids=self.ids_gpu[0, :n], out_ids=self.ids_gpu[1, :n],
    )
    return ForwardContext(
      tokens=self.meta_gpu[0, :total], positions=self.meta_gpu[1, :total],
      kv_slots=self.meta_gpu[2, :total], need_selected_hidden=True,
      gdn=gdn, attn_plan=('paged', self.plans[kind][0]), gdn_trace=trace,
    )

  def _capture(self, size, kind, spans, warmup=False):
    # Only decode has N == B and max_len == 1 in both conv and GDN.
    # Varlen graphs must cover all slots even on a partially occupied batch.
    decode = kind == 'decode'
    b = self.params.scheduler.max_seqs
    if not decode and len(spans) < b:
      spans = spans + [(size, size)] * (b - len(spans))
    trace = None if decode else [None] * self.params.model.num_layers
    max_q = 1 if decode else FUSED_GDN_MAX_Q
    ctx = self._context(size, spans, max_q, kind, trace)
    views = self.outputs[:, :size].unbind()

    def forward():
      final, selected = self.model.model(ctx, self.cache)
      for dst, src in zip(views, (final, *selected), strict=True):
        dst.copy_(src)

    # Never warm up on live state: only replay should advance it.
    if warmup:
      with self.projections:
        forward()
    graph = torch.cuda.CUDAGraph()
    capture = torch.cuda.graph(graph, pool=self.pool, stream=self.stream)
    with capture, self.projections:
      forward()
    bucket = _GraphBucket(graph, views[0], views[1:], trace)
    self.buckets[size, kind] = bucket
    return bucket

  @torch.inference_mode()
  def run(self, rows, out_gdn_ids, total):
    n  = len(rows)
    b  = self.params.scheduler.max_seqs
    bs = self.params.cache.block_size
    if not (0 < n <= b and 0 < total <= VERIFY_BUCKETS[-1]):
      raise ValueError('verify batch exceeds graph capacity')
    kind = _graph_kind(self.params, total, n)
    tokens, positions, slots = self.meta
    spans, tables, lengths = [], [], []
    start = max_q = 0
    for i, (seq, table, draft) in enumerate(rows):
      q = 1 + len(draft)
      if not 0 < q <= FUSED_GDN_MAX_Q:
        raise ValueError('verify query outside fused GDN range')
      max_q = max(max_q, q)
      cached = seq.num_cached_tokens
      end = start + q
      tokens[start] = seq.tokens[-1]
      if draft:
        tokens[start + 1:end] = draft
      for row, pos in enumerate(range(cached, cached + q), start):
        page, offset = divmod(pos, bs)
        positions[row] = pos
        slots[row]     = table[page] * bs + offset
      spans.append((start, end))
      tables.append(table)
      lengths.append(cached + q)
      self.ids[0, i] = seq.gdn
      self.qo[i + 1] = end
      start = end
    assert start == total
    self.ids[1, :n] = out_gdn_ids
    if n < b:
      self.ids[:, n:] = -1

    self.meta_gpu.copy_(self.meta_cpu, non_blocking=True)
    self.ids_gpu.copy_(self.ids_cpu, non_blocking=True)
    self._plan(kind, tables, lengths)
    bucket = self.buckets.get((total, kind))
    if bucket is None:
      bucket = self._capture(total, kind, spans)
    bucket.graph.replay()
    head = self.model.lm_head
    logits = self.projections.try_lt(bucket.final, head.weight)
    if logits is None:
      logits = head(bucket.final)
    ctx = self._context(total, spans, max_q, kind, bucket.gdn_trace)
    return logits, bucket.final, bucket.selected, ctx

def verify_forward(
  seqs, extras, pairs, blocks, alt_gdn, need_selected, model, graph,
):
  rows, ids, shadows = ForwardContext.verify(
    seqs, extras, pairs, blocks, alt_gdn,
  )
  if graph is not None:
    total = 0
    for _, _, draft in rows:
      q = 1 + len(draft)
      total += q
      if q > FUSED_GDN_MAX_Q or total > VERIFY_BUCKETS[-1]:
        break
    else:
      return (*graph.run(rows, ids, total), shadows)
  ctx = ForwardContext._pack(rows, blocks.params, False, need_selected, ids)
  return (*model(ctx, blocks.cache, last_only=False), ctx, shadows)

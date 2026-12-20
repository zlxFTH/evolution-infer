from dataclasses import dataclass

import torch

from ..ops.attention.paged_attn import _workspace, paged_meta
from .attn import PagedContext, empty_mask

@dataclass(slots=True)
class _DraftBucket:
  graph     : torch.cuda.CUDAGraph
  last_gpu  : torch.Tensor
  last_cpu  : torch.Tensor
  starts_gpu: torch.Tensor
  starts_cpu: torch.Tensor
  arange_s  : torch.Tensor
  qo_cpu    : torch.Tensor
  qo_gpu    : torch.Tensor
  pctx      : object
  wrapper   : object
  tok_out      : torch.Tensor
  prob_out     : torch.Tensor
  tok_cpu      : torch.Tensor
  prob_cpu     : torch.Tensor
  step_conf_out: torch.Tensor | None = None
  logits_out   : torch.Tensor | None = None
  step_conf_cpu: torch.Tensor | None = None

class DraftGraphRunner:
  def __init__(
    self, model, cache, embed_tokens, lm_head, params, return_logits=False,
  ):
    self.params        = params
    self.return_logits = return_logits
    max_seqs    = params.scheduler.max_seqs
    buckets     = sorted(
      {b for b in (1, 2, 4, 8, 16) if b <= max_seqs} | {max_seqs},
    )
    pool = torch.cuda.graph_pool_handle()

    self.buckets = {}
    for b in reversed(buckets):
      self.buckets[b] = self._capture(
        b, model, cache, embed_tokens, lm_head, pool,
      )
    self.sizes = buckets

  def _capture(self, b, model, cache, embed_tokens, lm_head, pool):
    import flashinfer

    dev        = self.params.runtime.device
    dtype      = self.params.runtime.dtype
    d          = self.params.dspark
    block_size = self.params.cache.block_size
    max_pages  = (
      (self.params.runtime.max_tot_tokens + block_size - 1) // block_size
    )
    s          = d.normal_size + 1

    last_gpu   = torch.zeros(b, dtype=torch.long, device=dev)
    last_cpu   = torch.empty(b, dtype=torch.long, pin_memory=True)
    starts_gpu = torch.zeros(b, dtype=torch.long, device=dev)
    starts_cpu = torch.empty(b, dtype=torch.long, pin_memory=True)
    arange_s   = torch.arange(s, dtype=torch.long, device=dev)

    qo_cpu      = torch.arange(0, (b + 1) * s, s, dtype=torch.int32)
    qo_gpu      = qo_cpu.to(dev)
    indptr_buf  = torch.empty(b + 1, dtype=torch.int32, device=dev)
    indices_buf = torch.empty(b * max_pages, dtype=torch.int32, device=dev)
    last_buf    = torch.empty(b, dtype=torch.int32, device=dev)
    wrapper     = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
      _workspace(dev), "NHD", use_cuda_graph=True,
      qo_indptr_buf=qo_gpu,
      paged_kv_indptr_buf=indptr_buf,
      paged_kv_indices_buf=indices_buf,
      paged_kv_last_page_len_buf=last_buf,
    )
    wrapper.plan(
      qo_cpu,
      torch.arange(b + 1, dtype=torch.int32),
      torch.zeros(b, dtype=torch.int32),
      torch.ones(b, dtype=torch.int32),
      d.num_heads, d.num_kv_heads, d.head_dim, block_size,
      causal=False, q_data_type=dtype, kv_data_type=dtype,
    )

    empty_mask(dev)
    pctx = PagedContext(qo_cpu.tolist(), [1] * b, [[0]] * b, qo_gpu, wrapper)
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
      for _ in range(3):
        pos = (starts_gpu[:, None] + arange_s[None, :]).flatten()
        model.draft_greedy_tensors(
          last_gpu, pos, cache, pctx, embed_tokens, lm_head,
          return_logits=self.return_logits,
        )
    torch.cuda.current_stream(dev).wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
      pos = (starts_gpu[:, None] + arange_s[None, :]).flatten()
      out = model.draft_greedy_tensors(
        last_gpu, pos, cache, pctx, embed_tokens, lm_head,
        return_logits=self.return_logits,
      )

    tok_cpu = torch.empty(
      (b, d.normal_size), dtype=torch.long, pin_memory=True,
    )
    prob_cpu = torch.empty(
      (b, d.normal_size), dtype=torch.float32, pin_memory=True,
    )
    if self.return_logits:
      tok_out, prob_out, step_conf_out, logits_out = out[:4]
      step_conf_cpu = torch.empty(
        (b, d.normal_size), dtype=torch.float32, pin_memory=True,
      )
    else:
      tok_out, prob_out = out
      step_conf_out = logits_out = step_conf_cpu = None

    return _DraftBucket(
      graph=graph, last_gpu=last_gpu, last_cpu=last_cpu,
      starts_gpu=starts_gpu, starts_cpu=starts_cpu, arange_s=arange_s,
      qo_cpu=qo_cpu, qo_gpu=qo_gpu, pctx=pctx, wrapper=wrapper,
      tok_out=tok_out, prob_out=prob_out, tok_cpu=tok_cpu, prob_cpu=prob_cpu,
      step_conf_out=step_conf_out, logits_out=logits_out,
      step_conf_cpu=step_conf_cpu,
    )

  def replay(self, block_tables, ctx_lens, last_ids):
    n          = len(last_ids)
    b          = next(size for size in self.sizes if size >= n)
    bucket     = self.buckets[b]
    dtype      = self.params.runtime.dtype
    d          = self.params.dspark
    block_size = self.params.cache.block_size

    bucket.last_cpu[:n].copy_(torch.tensor(last_ids, dtype=torch.long))
    bucket.starts_cpu[:n].copy_(torch.tensor(ctx_lens, dtype=torch.long))
    if n < b:
      bucket.last_cpu[n:].zero_()
      bucket.starts_cpu[n:].zero_()
      btables = list(block_tables) + [[0]] * (b - n)
      qlens   = list(ctx_lens) + [1] * (b - n)
    else:
      btables, qlens = block_tables, ctx_lens

    bucket.last_gpu.copy_(bucket.last_cpu, non_blocking=True)
    bucket.starts_gpu.copy_(bucket.starts_cpu, non_blocking=True)
    indptr, indices, last_len = paged_meta(btables, qlens, block_size)
    bucket.wrapper.plan(
      bucket.qo_cpu, indptr, indices, last_len,
      d.num_heads, d.num_kv_heads, d.head_dim, block_size,
      causal=False, q_data_type=dtype, kv_data_type=dtype,
    )
    bucket.graph.replay()
    return bucket

  def launch(self, block_tables, ctx_lens, last_ids):
    bucket = self.replay(block_tables, ctx_lens, last_ids)
    n = len(last_ids)
    bucket.tok_cpu[:n].copy_(bucket.tok_out[:n], non_blocking=True)
    bucket.prob_cpu[:n].copy_(bucket.prob_out[:n], non_blocking=True)
    if self.return_logits:
      bucket.step_conf_cpu[:n].copy_(
        bucket.step_conf_out[:n], non_blocking=True,
      )
    return bucket, n

  def wait(self, pending, stream=None):
    bucket, n = pending
    stream = stream or torch.cuda.current_stream(self.params.runtime.device)
    stream.synchronize()
    if self.return_logits:
      return (
        bucket.tok_cpu[:n].tolist(),
        bucket.prob_cpu[:n].tolist(),
        bucket.step_conf_cpu[:n].tolist(),
        bucket.logits_out[:n],
      )
    return bucket.tok_cpu[:n].tolist(), bucket.prob_cpu[:n].tolist(), None

  def run(self, block_tables, ctx_lens, last_ids):
    return self.wait(self.launch(block_tables, ctx_lens, last_ids))

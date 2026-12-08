import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.cache.cache import BatchContext, PagedCache
from evo_infer.model.attention import Attention
from evo_infer.ops.attention import paged_attention
from evo_infer.params import (
  Cache as CacheParams, Model, Params, Runtime,
)

class FlashStub:
  def __init__(self):
    self.calls = []

  def varlen(self, q, k, v, cu_q, cu_k, max_q, max_k, **kw):
    self.calls.append(('varlen', q, k, v, cu_q, cu_k, max_q, max_k, kw))
    return torch.zeros_like(q)

  def kvcache(self, q, k_cache, v_cache, **kw):
    self.calls.append(('kvcache', q, k_cache, v_cache, kw))
    return torch.zeros_like(q)

  def module(self):
    return SimpleNamespace(
      flash_attn_varlen_func=self.varlen,
      flash_attn_with_kvcache=self.kvcache,
    )

class AttnOpsTest(unittest.TestCase):
  block_size = 4
  heads, kv_heads, dim = 4, 2, 8

  def setUp(self):
    torch.manual_seed(7)

  def make_case(self, q_lens, ctx_lens, *, is_prefill):
    shape = (32, self.block_size, self.kv_heads, self.dim)
    k_cache, v_cache = torch.zeros(shape), torch.zeros(shape)
    k_flat, v_flat = k_cache.flatten(0, 1), v_cache.flatten(0, 1)
    total = sum(ctx_lens)
    k_all = torch.randn(total, self.kv_heads, self.dim)
    v_all = torch.randn(total, self.kv_heads, self.dim)

    tables, keys, values, slots, new_k, new_v = [], [], [], [], [], []
    page, off = 0, 0
    for q_len, ctx_len in zip(q_lens, ctx_lens):
      pages = (ctx_len + self.block_size - 1) // self.block_size
      table = list(range(page, page + pages))
      page += pages
      ids = torch.tensor([
        p * self.block_size + j for p in table
        for j in range(self.block_size)
      ])[:ctx_len]
      k, v = k_all[off:off + ctx_len], v_all[off:off + ctx_len]
      k_flat[ids], v_flat[ids] = k, v
      tables.append(table)
      keys.append(k)
      values.append(v)
      slots.append(ids[-q_len:])
      new_k.append(k[-q_len:])
      new_v.append(v[-q_len:])
      off += ctx_len

    cu = [0]
    for n in q_lens:
      cu.append(cu[-1] + n)
    gdn_ids = list(range(len(q_lens)))
    ctx = BatchContext(
      is_prefill=is_prefill, q_offsets=cu, q_lens=list(q_lens),
      kv_lens=list(ctx_lens), kv_slots=torch.cat(slots),
      block_tables=tables, gdn_ids=gdn_ids,
      q_offsets_t=torch.tensor(cu, dtype=torch.int32),
      gdn_ids_t=torch.tensor(gdn_ids, dtype=torch.int32),
      max_q_len=max(q_lens),
    )
    return {
      'q': torch.randn(sum(q_lens), self.heads, self.dim),
      'k': torch.cat(new_k), 'v': torch.cat(new_v),
      'k_cache': k_cache, 'v_cache': v_cache, 'ctx': ctx,
      'keys': keys, 'values': values,
    }

  def reference(self, q, k, v, q_len, ctx_len):
    mask = causal_lower_right(q_len, ctx_len) if q_len > 1 else None
    q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    out = F.scaled_dot_product_attention(
      q, k, v, attn_mask=mask, enable_gqa=True,
    )
    return out.squeeze(0).transpose(0, 1)

  def dispatch(self, c, backend='pytorch'):
    return paged_attention(
      c['q'], c['k'], c['v'], c['k_cache'], c['v_cache'], c['ctx'],
      backend=backend,
    )

  def run_flash(self, stub, c):
    with patch.dict(sys.modules, {'flash_attn': stub.module()}):
      return self.dispatch(c, backend='flash_attn')

  def test_pytorch_matches_direct_attention(self):
    cases = [
      ('prefill', [3, 2], [3, 2], True),
      ('decode', [1, 1], [5, 3], False),
      ('verify', [2, 3], [5, 6], False),
    ]
    for name, q_lens, ctx_lens, is_prefill in cases:
      with self.subTest(case=name):
        c = self.make_case(q_lens, ctx_lens, is_prefill=is_prefill)
        out = self.dispatch(c)
        self.assertEqual(out.shape, c['q'].shape)
        for i, (q_len, ctx_len) in enumerate(zip(q_lens, ctx_lens)):
          start = c['ctx'].q_offsets[i]
          end = start + q_len
          expect = self.reference(
            c['q'][start:end], c['keys'][i], c['values'][i],
            q_len, ctx_len,
          )
          self.assertTrue(torch.allclose(out[start:end], expect))

  def test_flash_prefill(self):
    c = self.make_case([3, 2], [3, 2], is_prefill=True)
    stub = FlashStub()
    out = self.run_flash(stub, c)
    self.assertEqual(out.shape, c['q'].shape)
    kind, q, k, v, cu_q, cu_k, max_q, max_k, kw = stub.calls[0]
    self.assertEqual(kind, 'varlen')
    self.assertEqual(q.shape, c['q'].shape)
    self.assertIs(k, c['k'])
    self.assertIs(v, c['v'])
    self.assertEqual(cu_q.dtype, torch.int32)
    self.assertEqual(cu_q.tolist(), [0, 3, 5])
    self.assertTrue(torch.equal(cu_q, cu_k))
    self.assertEqual((max_q, max_k), (3, 3))
    self.assertEqual(kw, {'causal': True})

  def test_flash_decode(self):
    c = self.make_case([1, 1], [5, 3], is_prefill=False)
    stub = FlashStub()
    out = self.run_flash(stub, c)
    self.assertEqual(out.shape, c['q'].shape)
    kind, q, k_cache, v_cache, kw = stub.calls[0]
    self.assertEqual(kind, 'kvcache')
    self.assertEqual(q.shape, (2, 1, self.heads, self.dim))
    self.assertIs(k_cache, c['k_cache'])
    self.assertIs(v_cache, c['v_cache'])
    seqlens = kw['cache_seqlens']
    self.assertEqual(seqlens.dtype, torch.int32)
    self.assertEqual(seqlens.tolist(), [5, 3])
    table = kw['block_table']
    self.assertEqual(table.dtype, torch.int32)
    self.assertEqual(table.shape, (2, 2))
    self.assertEqual(table.tolist(), [[0, 1], [2, -1]])
    self.assertTrue(kw['causal'])

  def test_flash_paged_history(self):
    cases = [('verify', False), ('chunked', True)]
    for name, is_prefill in cases:
      with self.subTest(case=name):
        c = self.make_case([2, 3], [5, 6], is_prefill=is_prefill)
        stub = FlashStub()
        out = self.run_flash(stub, c)
        self.assertEqual(out.shape, c['q'].shape)
        kind, q, k, v, cu_q, cu_k, max_q, max_k, kw = stub.calls[0]
        self.assertEqual(kind, 'varlen')
        self.assertEqual(q.shape, c['q'].shape)
        self.assertIs(k, c['k_cache'])
        self.assertIs(v, c['v_cache'])
        self.assertEqual(cu_q.tolist(), [0, 2, 5])
        self.assertEqual(cu_k.dtype, torch.int32)
        self.assertEqual(cu_k.tolist(), [0, 5, 11])
        self.assertEqual((max_q, max_k), (3, 6))
        self.assertTrue(kw['causal'])
        table = kw['block_table']
        self.assertEqual(table.dtype, torch.int32)
        self.assertEqual(table.tolist(), [[0, 1], [2, 3]])

  def test_unimplemented_and_unknown_backend(self):
    c = self.make_case([3], [3], is_prefill=True)
    with self.assertRaises(AssertionError):
      self.dispatch(c, backend='my_attn')
    with self.assertRaises(AssertionError):
      self.dispatch(c, backend='bogus')

  def cfg(self):
    return Model(
      hidden_size=16, intermediate_size=24, max_positions=32, rotary_dim=4,
      num_heads=self.heads, num_kv_heads=self.kv_heads, head_dim=self.dim,
      block=4, vocab_size=16, num_hidden_layers=4,
    )

  def test_attention_uses_configured_backend(self):
    cfg = self.cfg()
    params = Params(
      runtime=Runtime(device='cpu', dtype=torch.float32), model=cfg,
      cache=CacheParams(block_size=self.block_size),
    )
    attn = Attention(3, params).eval()
    positions = torch.arange(5)
    x = torch.randn(5, cfg.hidden_size)
    ctx = BatchContext(
      is_prefill=True, q_offsets=[0, 3, 5], q_lens=[3, 2],
      kv_lens=[3, 2], kv_slots=torch.tensor([0, 1, 2, 4, 5]),
      block_tables=[[0], [1]], gdn_ids=[0, 1],
      q_offsets_t=torch.tensor([0, 3, 5], dtype=torch.int32),
      gdn_ids_t=torch.tensor([0, 1], dtype=torch.int32),
      max_q_len=3,
    )
    cache = PagedCache(2, params)

    with torch.inference_mode():
      out = attn(positions, x, cache, ctx)
    self.assertGreater(out.abs().sum().item(), 0)

    cache.params.runtime.attn_backend = 'flash_attn'
    stub = FlashStub()
    with patch.dict(sys.modules, {'flash_attn': stub.module()}):
      with torch.inference_mode():
        stub_out = attn(positions, x, cache, ctx)
    self.assertEqual(len(stub.calls), 1)
    self.assertEqual(stub.calls[0][0], 'varlen')
    self.assertEqual(stub_out.count_nonzero().item(), 0)

    cache.params.runtime.attn_backend = 'my_attn'
    with self.assertRaises(AssertionError):
      attn(positions, x, cache, ctx)

    cache.params.runtime.attn_backend = 'bogus'
    with self.assertRaises(AssertionError):
      attn(positions, x, cache, ctx)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)

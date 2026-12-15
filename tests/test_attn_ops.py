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

from evo_infer.cache.batch import Batch
from evo_infer.cache.cache import PagedCache
from evo_infer.model.attention import Attention
from evo_infer.model.rope import RoPE
from evo_infer.ops.attention import paged_attn, paged_attention
from evo_infer.ops.norm import rms_norm
from evo_infer.ops.rope import apply_rope
from evo_infer.params import Cache as CacheParams, Model, Params, Runtime

class WrapperStub:
  def __init__(self, kind, ws, layout, **kw):
    self.kind = kind
    self.ws = ws
    self.layout = layout
    self.init_kw = kw
    self.plans = []
    self.runs = []

  def plan(self, *args, **kw):
    self.plans.append((args, kw))

  def run(self, q, *args):
    self.runs.append((q, args))
    return torch.zeros_like(q)

class FlashInferStub:
  def __init__(self):
    self.wrappers = {}

  def make(self, kind):
    def ctor(ws, layout, **kw):
      w = WrapperStub(kind, ws, layout, **kw)
      self.wrappers[kind] = w
      return w
    return ctor

  def module(self):
    return SimpleNamespace(
      BatchDecodeWithPagedKVCacheWrapper=self.make('decode'),
      BatchPrefillWithPagedKVCacheWrapper=self.make('paged'),
      BatchPrefillWithRaggedKVCacheWrapper=self.make('ragged'),
    )

class AttnOpsTest(unittest.TestCase):
  block_size = 4
  heads, kv_heads, dim = 4, 2, 8

  def setUp(self):
    torch.manual_seed(7)
    paged_attn._WORKSPACES.clear()
    paged_attn._WRAPPERS.clear()
    self.params = Params(
      runtime=Runtime(device='cpu', dtype=torch.float32),
      model=Model(
        hidden_size=16, intermediate_size=24, max_positions=32, rotary_dim=4,
        num_heads=self.heads, num_kv_heads=self.kv_heads, head_dim=self.dim,
        block=4, vocab_size=16, num_layers=4,
      ),
      cache=CacheParams(block_size=self.block_size),
    )

  def make_case(self, q_lens, ctx_lens, *, is_prefill):
    shape = (32, self.block_size, self.kv_heads, self.dim)
    k_cache, v_cache = torch.zeros(shape), torch.zeros(shape)
    k_flat, v_flat = k_cache.flatten(0, 1), v_cache.flatten(0, 1)
    total = sum(ctx_lens)
    k_all = torch.randn(total, self.kv_heads, self.dim)
    v_all = torch.randn(total, self.kv_heads, self.dim)

    tables, keys, values, slots, new_k, new_v = [], [], [], [], [], []
    off, page = 0, 0
    for q_len, ctx_len in zip(q_lens, ctx_lens):
      pages = (ctx_len + self.block_size - 1) // self.block_size
      table = list(range(page, page + pages))
      page += pages
      ids = torch.tensor([
        table[pos // self.block_size] * self.block_size
        + pos % self.block_size
        for pos in range(ctx_len)
      ], dtype=torch.long)
      k, v = k_all[off:off + ctx_len], v_all[off:off + ctx_len]
      k_flat[ids], v_flat[ids] = k, v
      tables.append(table)
      keys.append(k)
      values.append(v)
      slots.append(ids[-q_len:])
      new_k.append(k[-q_len:])
      new_v.append(v[-q_len:])
      off += ctx_len

    seqs = [
      SimpleNamespace(
        num_cached_tokens=kv - q, num_scheduled_tokens=q,
        token_ids=list(range(kv)), block_table=tables[i], gdn_id=i,
      )
      for i, (q, kv) in enumerate(zip(q_lens, ctx_lens))
    ]
    batch = Batch.from_seqs(seqs, self.params, is_prefill, need_selected=False)
    torch.testing.assert_close(batch.kv_slots, torch.cat(slots))
    return {
      'q': torch.randn(sum(q_lens), self.heads, self.dim),
      'k': torch.cat(new_k), 'v': torch.cat(new_v),
      'k_cache': k_cache, 'v_cache': v_cache, 'batch': batch,
      'keys': keys, 'values': values,
    }

  def reference(self, q, k, v, q_len, ctx_len):
    mask = causal_lower_right(q_len, ctx_len) if q_len > 1 else None
    q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    out = F.scaled_dot_product_attention(
      q, k, v, attn_mask=mask, enable_gqa=True,
    )
    return out.squeeze(0).transpose(0, 1)

  def test_pytorch_matches_direct_attention(self):
    cases = [
      ('prefill', [3, 2], [3, 2], True),
      ('decode', [1, 1], [5, 3], False),
      ('verify', [2, 3], [5, 6], False),
    ]
    for name, q_lens, ctx_lens, is_prefill in cases:
      with self.subTest(case=name):
        c = self.make_case(q_lens, ctx_lens, is_prefill=is_prefill)
        out = paged_attention(
          c['q'], c['k'], c['v'], c['k_cache'], c['v_cache'], c['batch'],
        )
        self.assertEqual(out.shape, c['q'].shape)
        for i, (q_len, ctx_len) in enumerate(zip(q_lens, ctx_lens)):
          start = c['batch'].q_offsets[i]
          end = start + q_len
          expect = self.reference(
            c['q'][start:end], c['keys'][i], c['values'][i],
            q_len, ctx_len,
          )
          self.assertTrue(torch.allclose(out[start:end], expect))

  def flashinfer_case(self, q_lens, kv_lens, is_prefill):
    stub = FlashInferStub()
    self.params.runtime.dtype = torch.bfloat16
    with (
      patch.dict(sys.modules, {'flashinfer': stub.module()}),
      patch.object(paged_attn, '_use_flashinfer', return_value=True),
    ):
      c = self.make_case(q_lens, kv_lens, is_prefill=is_prefill)
    return stub, c

  def run_flashinfer(self, c):
    return paged_attention(
      c['q'], c['k'], c['v'], c['k_cache'], c['v_cache'], c['batch'],
    )

  def test_flashinfer_prefill_and_plan_reuse(self):
    stub, c = self.flashinfer_case([3, 2], [3, 2], is_prefill=True)
    w = stub.wrappers['ragged']
    self.assertEqual(len(w.plans), 1)
    self.assertFalse(w.runs)
    out1 = self.run_flashinfer(c)
    out2 = self.run_flashinfer(c)
    self.assertEqual(out1.shape, c['q'].shape)
    self.assertEqual(out2.shape, c['q'].shape)
    self.assertEqual(w.layout, 'NHD')
    self.assertEqual(len(w.plans), 1)
    self.assertEqual(len(w.runs), 2)
    args, kw = w.plans[0]
    self.assertEqual(args[0].tolist(), [0, 3, 5])
    self.assertEqual(args[2:5], (self.heads, self.kv_heads, self.dim))
    self.assertTrue(kw['causal'])

  def test_flashinfer_decode(self):
    stub, c = self.flashinfer_case([1, 1], [5, 3], is_prefill=False)
    out = self.run_flashinfer(c)
    self.assertEqual(out.shape, c['q'].shape)
    w = stub.wrappers['decode']
    self.assertEqual(w.init_kw, {'use_tensor_cores': True})
    self.assertEqual(len(w.plans), 1)
    args, _ = w.plans[0]
    self.assertEqual(args[0].tolist(), [0, 2, 3])
    self.assertEqual(args[1].tolist(), [0, 1, 2])
    self.assertEqual(args[2].tolist(), [1, 3])
    self.assertEqual(
      args[3:7], (self.heads, self.kv_heads, self.dim, self.block_size),
    )

  def test_flashinfer_paged_history(self):
    for name, is_prefill in (('verify', False), ('chunked', True)):
      with self.subTest(case=name):
        paged_attn._WRAPPERS.clear()
        stub, c = self.flashinfer_case([2, 3], [5, 6], is_prefill)
        out = self.run_flashinfer(c)
        self.assertEqual(out.shape, c['q'].shape)
        w = stub.wrappers['paged']
        args, kw = w.plans[-1]
        self.assertEqual(args[0].tolist(), [0, 2, 5])
        self.assertEqual(args[1].tolist(), [0, 2, 4])
        self.assertEqual(args[2].tolist(), [0, 1, 2, 3])
        self.assertEqual(args[3].tolist(), [1, 2])
        self.assertTrue(kw['causal'])

  def test_attention_forward(self):
    attn = Attention(3, self.params, RoPE(self.params)).eval()
    x = torch.randn(5, self.params.model.hidden_size)
    batch = self.make_case([3, 2], [3, 2], is_prefill=True)['batch']
    cache = PagedCache(2, self.params)
    with torch.inference_mode():
      out = attn(x, cache, batch)
    self.assertEqual(out.shape, x.shape)
    self.assertGreater(out.abs().sum().item(), 0)

  @torch.inference_mode()
  def test_fused_and_plain_qk_norm_use_the_same_eps(self):
    self.params.model.rms_norm_eps = 0.125
    attn  = Attention(3, self.params, RoPE(self.params)).eval()
    batch = Batch.single(torch.tensor([1, 2, 3]), self.params)
    cache = PagedCache(1, self.params)
    x     = torch.randn(3, self.params.model.hidden_size)
    ref   = attn(x, cache, batch)

    def fused(q_gate, k, pos, cos, sin, q_weight, k_weight, eps):
      self.assertEqual(eps, self.params.model.rms_norm_eps)
      q, gate = q_gate.chunk(2, dim=-1)
      q = rms_norm(q, q_weight, eps)
      k = rms_norm(k, k_weight, eps)
      q, k = apply_rope(q, k, cos[pos], sin[pos])
      return q, k, gate.flatten(1)

    with (
      patch(
        "evo_infer.model.attention.can_use_fused_qk_norm_rope",
        return_value=True,
      ),
      patch(
        "evo_infer.model.attention.fused_qk_norm_rope", side_effect=fused,
      ) as kernel,
    ):
      torch.testing.assert_close(attn(x, cache, batch), ref, rtol=0, atol=0)
      kernel.assert_called_once()

  def test_paged_cross_attention_matches_dense(self):
    devices = [('cpu', torch.float32)]
    if torch.cuda.is_available():
      devices.append(('cuda', torch.bfloat16))
    bs = 16
    for dev, dtype in devices:
      torch.manual_seed(1120)
      h_q, h_kv, d = 16, 4, 128
      k_cache = torch.randn((16, bs, h_kv, d), device=dev, dtype=dtype)
      v_cache = torch.randn((16, bs, h_kv, d), device=dev, dtype=dtype)
      btables = [[0, 3, 5], [2, 1]]
      kv_lens = [37, 21]
      q_lens  = [8, 8]
      q_off   = [0, 8, 16]
      q       = torch.randn((16, h_q, d), device=dev, dtype=dtype)
      k_blk   = torch.randn((16, h_kv, d), device=dev, dtype=dtype)
      v_blk   = torch.randn((16, h_kv, d), device=dev, dtype=dtype)
      trie    = torch.ones((8, 8), dtype=torch.bool, device=dev).tril()
      trie[4:, 1:4] = False
      for name, mask in (('bi', None), ('causal', 'causal'), ('trie', trie)):
        with self.subTest(dev=dev, mask=name):
          ctx = paged_attn.PagedContext(
            q_off, kv_lens, btables,
            torch.tensor(q_off, dtype=torch.int32, device=dev),
          )
          got = paged_attn.paged_cross_attention(
            q, k_blk, v_blk, k_cache, v_cache, ctx, mask,
          )
          ref = paged_attn._cpu_paged_cross_attention(
            q, k_blk, v_blk, k_cache, v_cache, ctx, mask,
          )
          tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
          self.assertLess((got - ref).abs().max().item(), tol)

  def test_fused_interleaved_rope_matches_ref(self):
    if not torch.cuda.is_available():
      self.skipTest("CUDA not available")
    from evo_infer.ops.rope import (
      apply_interleaved_rope, split_qkv_interleaved_rope,
    )

    torch.manual_seed(1120)
    n, h_q, h_kv, d, base = 37, 16, 4, 128, 10000000.0
    qkv = torch.randn(
      (n, h_q + 2 * h_kv, d), device="cuda", dtype=torch.bfloat16,
    )
    pos = torch.randint(0, 16384, (n,), device="cuda", dtype=torch.long)

    def ref_rope(x):
      half = d // 2
      freq = torch.arange(half, device=x.device, dtype=torch.float32) / half
      ang  = pos[:, None, None].float() / (base ** freq)
      c, s = ang.cos(), ang.sin()
      x0, x1 = x[..., 0::2].float(), x[..., 1::2].float()
      return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)

    with torch.inference_mode():
      q_f, k_f, v_f = split_qkv_interleaved_rope(qkv, pos, h_q, h_kv, base)
      q_raw, k_raw, v_raw = qkv.split((h_q, h_kv, h_kv), dim=1)
      q_one = apply_interleaved_rope(q_raw, pos[:, None], base)

    self.assertLess((q_f.float() - ref_rope(q_raw)).abs().max().item(), 2e-2)
    self.assertLess((k_f.float() - ref_rope(k_raw)).abs().max().item(), 2e-2)
    self.assertLess((q_one.float() - q_f.float()).abs().max().item(), 1e-5)
    self.assertEqual((v_f - v_raw).abs().max().item(), 0.0)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)

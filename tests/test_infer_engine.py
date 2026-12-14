import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.cache.batch import Batch
from evo_infer.cache.block_manager import BlockManager, auto_num_blocks
from evo_infer.cache.cache import PagedCache
from evo_infer.ops.attention.kv_store import store_kvcache
from evo_infer.ops.gdn.chunk_gdn import CHUNK_SIZE, build_gdn_chunks
from evo_infer.engine.engine import LLMEngine
from evo_infer.engine.sequence import Sequence, SequenceStatus
from evo_infer.model.qwen import Qwen
from evo_infer.params import (
  Cache as CacheParams, Model, Params, Runtime, Scheduler, Spec,
)

def model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, num_linear_kernel=4,
    num_linear_kq_heads=2, num_linear_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, num_layers=4,
  )

class InferEngineTest(unittest.TestCase):
  prompts = [list(range(1, 14)), [6, 3], list(range(15, 22)), [8, 7, 5, 3]]

  def setUp(self):
    torch.manual_seed(23)
    self.model_cfg = model_cfg()
    self.model = Qwen(self.params()).eval()

  def params(self, *, max_seqs=3, max_batched_tokens=9,
             block_size=4, device="cpu", cfg=None):
    return Params(
      runtime=Runtime(device=device),
      scheduler=Scheduler(
        max_seqs=max_seqs,
        max_batched_tokens=max_batched_tokens,
      ),
      cache=CacheParams(block_size=block_size),
      model=cfg or self.model_cfg,
      spec=Spec(hidden_layers=()),
    )

  def engine(self, *, num_blocks=16, max_seqs=3):
    with patch("evo_infer.engine.engine.auto_num_blocks",
               return_value=num_blocks):
      return LLMEngine(
        self.model, params=self.params(max_seqs=max_seqs),
      )

  def test_auto_num_blocks_uses_free_cuda_memory(self):
    free, total = 3 << 30, 4 << 30
    params = Params(
      runtime=Runtime(device="cuda:0"),
      scheduler=Scheduler(max_seqs=2),
      cache=CacheParams(block_size=4, gpu_memory_utilization=0.5),
      model=self.model_cfg,
    )
    with patch.object(torch.cuda, "mem_get_info", return_value=(free, total)):
      actual = auto_num_blocks(params)
    # One attention layer (i % 4 == 3), three GDN layers.
    gdn = 3 * 2 * (40 * 3 * 2 + 6 * 4 * 4 * 4)
    block = 2 * 4 * 16 * 2
    budget = int(total * 0.5) - (total - free) - gdn
    self.assertEqual(actual, max(1, budget // block))

  def test_auto_num_blocks_deducts_spec_snapshot_and_sessions(self):
    free, total = 3 << 30, 4 << 30
    base = Params(
      runtime=Runtime(device="cuda:0", max_tot_tokens=1024),
      scheduler=Scheduler(max_seqs=2),
      cache=CacheParams(block_size=4, gpu_memory_utilization=0.5),
      model=self.model_cfg,
      spec=Spec(mode="none"),
    )
    mix = Params(
      runtime=Runtime(device="cuda:0", max_tot_tokens=1024),
      scheduler=Scheduler(max_seqs=2),
      cache=CacheParams(block_size=4, gpu_memory_utilization=0.5),
      model=self.model_cfg,
      spec=Spec(mode="mix"),
    )
    with patch.object(torch.cuda, "mem_get_info", return_value=(free, total)):
      n_base = auto_num_blocks(base)
      n_mix  = auto_num_blocks(mix)
    self.assertLess(n_mix, n_base)

  def test_dealloc_trims_or_frees_all_blocks(self):
    params = self.params(max_seqs=2, block_size=4)
    manager = BlockManager(8, params)
    seq = Sequence(list(range(10)), max_gen_tokens=4, params=params)
    manager.alloc(seq)
    self.assertCountEqual(seq.block_table, [0, 1, 2])
    # Only the first 6 tokens remain valid, so the last page is unused.
    manager.rollback(seq, 4)
    self.assertCountEqual(seq.block_table, [0, 1])
    self.assertCountEqual(manager.free_block_ids, [2, 3, 4, 5, 6, 7])
    self.assertEqual(seq.gdn_id, 0)
    self.assertCountEqual(manager.free_gdn_ids, [1])
    manager.dealloc(seq)
    self.assertEqual(seq.block_table, [])
    self.assertEqual(seq.gdn_id, -1)
    self.assertCountEqual(manager.free_block_ids, range(8))
    self.assertCountEqual(manager.free_gdn_ids, [0, 1])

  def test_batch_packs_cached_prefix_and_traces_only_verification(self):
    params = self.params(block_size=4)
    seq = Sequence([2, 3, 5, 7, 11], 4, params)
    seq.num_cached_tokens    = 3
    seq.num_scheduled_tokens = 2
    seq.gdn_id               = 1
    seq.block_table          = [2, 0]
    prefill = Batch.from_seqs(
      [seq], params, is_prefill=True, need_selected=True,
    )
    self.assertEqual(prefill.input_ids.tolist(), [7, 11])
    self.assertEqual(prefill.positions.tolist(), [3, 4])
    self.assertEqual(prefill.kv_slots.tolist(), [11, 0])
    self.assertEqual(prefill.q_lens, [2])
    self.assertEqual(prefill.kv_lens, [5])
    self.assertTrue(prefill.need_selected)
    self.assertIsNone(prefill.gdn_trace)

    verify = Batch.from_seqs(
      [seq], params, is_prefill=False, need_selected=False,
    )
    self.assertEqual(verify.gdn_trace, [None] * params.model.num_layers)
    self.assertFalse(verify.need_selected)
    seq.num_cached_tokens    = 4
    seq.num_scheduled_tokens = 1
    decode = Batch.from_seqs(
      [seq], params, is_prefill=False, need_selected=False,
    )
    self.assertIsNone(decode.gdn_trace)

  def test_gdn_only_keeps_boundaries_without_attention(self):
    batch = Batch.gdn_only([2, 3], [2, 0], torch.device("cpu"))
    self.assertEqual(batch.q_offsets, [0, 2, 5])
    self.assertEqual(batch.q_offsets_t.tolist(), batch.q_offsets)
    self.assertEqual(batch.gdn_ids_t.tolist(), [2, 0])
    self.assertEqual(batch.max_q_len, 3)
    self.assertIsNone(batch.input_ids)
    self.assertIsNone(batch.positions)
    self.assertIsNone(batch.kv_lens)
    self.assertIsNone(batch.kv_slots)
    self.assertIsNone(batch.block_tables)
    self.assertIsNone(batch.attn_plan)
    self.assertIsNone(batch.gdn_trace)

  def test_gdn_chunks_restart_at_sequence_boundaries(self):
    end = CHUNK_SIZE + 2
    count, starts, lens, offsets = build_gdn_chunks(
      [0, end, end + 3], torch.device("cpu"),
    )
    self.assertEqual(count, 3)
    self.assertEqual(starts.tolist(), [0, CHUNK_SIZE, end])
    self.assertEqual(lens.tolist(), [CHUNK_SIZE, 2, 3])
    self.assertEqual(offsets.tolist(), [0, 2, 3])

  def reference(self, prompt, count, eos=None):
    ids = list(prompt)
    output = []
    with torch.inference_mode():
      for _ in range(count):
        batch = Batch.single(torch.tensor(ids), self.model.params)
        cache = PagedCache(len(batch.block_tables[0]), self.model.params)
        cache.reset_gdn(0)
        logits, _, _ = self.model(batch, cache, last_only=True)
        token = logits[-1].argmax().item()
        ids.append(token)
        output.append(token)
        if token == eos:
          break
    return output

  def assert_released(self, engine, num_blocks, num_slots):
    self.assertTrue(engine.scheduler.is_finished())
    blocks = engine.block_manager
    self.assertCountEqual(blocks.free_block_ids, range(num_blocks))
    self.assertCountEqual(blocks.free_gdn_ids, range(num_slots))

  def test_greedy_continuous_batch(self):
    engine = self.engine()
    limits = [6, 3, 5, 2]
    seqs = [
      engine.add_request(prompt, max_gen_tokens=count)
      for prompt, count in zip(self.prompts, limits)
    ]
    self.assertEqual(engine.step(), [])
    self.assertEqual(seqs[0].status, SequenceStatus.WAITING)
    self.assertEqual(seqs[0].num_cached_tokens, 9)
    self.assertEqual(seqs[0].num_gen_tokens, 0)
    self.assertEqual(len(seqs[0].block_table), 4)
    completed = []
    batches = []

    forward = self.model.forward

    def record(batch, cache, last_only):
      batches.append((batch.is_prefill, batch.q_lens))
      return forward(batch, cache, last_only)

    with patch.object(self.model, "forward", side_effect=record):
      while not engine.scheduler.is_finished():
        finished = engine.step()
        if finished:
          completed.append(finished)

    self.assertIn((True, [4, 2, 3]), batches)
    self.assertIn((False, [1, 1, 1]), batches)
    self.assertGreater(len(completed), 1)
    self.assertCountEqual([seq for batch in completed for seq in batch], seqs)
    for seq, prompt, count in zip(seqs, self.prompts, limits):
      self.assertEqual(seq.gen_token_ids, self.reference(prompt, count))
    self.assert_released(engine, 16, 3)

  def test_ar_releases_unused_page_for_waiting_request(self):
    engine = self.engine(num_blocks=2, max_seqs=2)
    first = engine.add_request([2, 7, 9], 5)
    other = engine.add_request([4, 10, 6], 5)
    engine.step()
    engine.step()
    self.assertEqual(first.num_cached_tokens, 4)
    self.assertEqual(len(first.block_table), 1)
    self.assertEqual(other.status, SequenceStatus.WAITING)
    engine.step()
    self.assertEqual(other.status, SequenceStatus.RUNNING)

  def test_preemption_replays_and_releases_resources(self):
    prompts = [[2, 7, 9], [4, 10, 6]]
    # With two blocks the head evicts the tail; with three the tail evicts
    # itself after the head has claimed the last free block.
    for num_blocks, count in ((2, 5), (3, 7)):
      with self.subTest(num_blocks=num_blocks):
        engine = self.engine(num_blocks=num_blocks, max_seqs=2)
        scheduler = engine.scheduler
        with patch.object(
          scheduler, "preempt", wraps=scheduler.preempt,
        ) as evict:
          actual = engine.generate(prompts, max_gen_tokens=count)
        evict.assert_called()
        evicted = evict.call_args_list[0].args[0]
        self.assertEqual(
          evicted.token_ids[:evicted.num_prompt_tokens], prompts[1],
        )
        self.assertEqual(actual, [self.reference(p, count) for p in prompts])
        self.assert_released(engine, num_blocks, 2)

  def test_eos_stops_only_the_matching_sequence(self):
    prompt = self.prompts[0]
    eos = self.reference(prompt, 1)[0]
    count = 5
    cfg = replace(self.model_cfg, eos_token_id=eos)
    with patch(
      "evo_infer.engine.engine.auto_num_blocks", return_value=16,
    ):
      engine = LLMEngine(
        self.model,
        params=self.params(
          max_seqs=2, max_batched_tokens=4096, cfg=cfg,
        ),
      )
    prompts = [prompt, self.prompts[1]]
    expected = [self.reference(p, count, eos=eos) for p in prompts]
    self.assertEqual(expected[0], [eos])
    self.assertGreater(len(expected[1]), 1)
    self.assertEqual(
      engine.generate(prompts, max_gen_tokens=count), expected,
    )

  def test_max_tot_tokens_caps_total_length(self):
    prompt = self.prompts[0]
    for max_tot_tokens, expected in ((16, 3), (len(prompt), 0)):
      with self.subTest(max_tot_tokens=max_tot_tokens):
        params = self.params()
        params.runtime.max_tot_tokens = max_tot_tokens
        with patch(
          "evo_infer.engine.engine.auto_num_blocks", return_value=16,
        ):
          engine = LLMEngine(self.model, params=params)
        seq = engine.add_request(prompt, max_gen_tokens=8)
        self.assertEqual(seq.max_gen_tokens, expected)
        generated = engine.generate([prompt], max_gen_tokens=8)
        self.assertEqual(len(generated[0]), expected)

  def test_gdn_snapshot_restores_only_selected_slots(self):
    cache = PagedCache(
      2, self.params(max_seqs=3, block_size=4, device="cpu"),
    )
    for buf in (cache.conv_buf, cache.recur_buf):
      buf.normal_()
    slots = [2, 0]
    snapshot = cache.snapshot_gdn(slots)
    expected = cache.snapshot_gdn([0, 1, 2])
    for slot in slots:
      cache.reset_gdn(slot)
    for buf in (cache.conv_buf, cache.recur_buf):
      self.assertEqual(buf[:, slots].count_nonzero().item(), 0)
      buf[:, 1].fill_(1)
    cache.restore_gdn(slots, snapshot)
    for buf, original in zip((cache.conv_buf, cache.recur_buf), expected):
      self.assertTrue(torch.equal(buf[:, slots], original[:, slots]))
      self.assertTrue(torch.equal(buf[:, 1], torch.ones_like(buf[:, 1])))

  def test_store_writes_slots_and_ignores_padding(self):
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device in devices:
      with self.subTest(device=device):
        cache = PagedCache(
          3, self.params(max_seqs=1, block_size=4, device=device),
        )
        k, v = cache.k_cache[3].zero_(), cache.v_cache[3].zero_()
        key = torch.arange(6, device=device)[:, None, None].expand(6, 2, 8)
        slots = torch.tensor([8, 9, -1, 10, 11, 0], device=device)
        store_kvcache(key, key + 1, k, v, slots)
        valid = slots >= 0
        keys = k.flatten(0, 1)[slots[valid]]
        values = v.flatten(0, 1)[slots[valid]]
        self.assertTrue(torch.equal(keys, key[valid].to(k.dtype)))
        self.assertTrue(torch.equal(values, (key[valid] + 1).to(v.dtype)))
        self.assertEqual(k[1].count_nonzero().item(), 0)
        self.assertEqual(v[2, -1, 0, 0].item(), 5)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)

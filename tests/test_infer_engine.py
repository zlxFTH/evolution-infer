import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.cache.batch import Batch
from evo_infer.cache.block_manager import (
  BlockManager, auto_num_blocks, gdn_state_bytes,
)
from evo_infer.cache.cache import PagedCache
from evo_infer.ops.attention.kv_store import store_kvcache
from evo_infer.ops.gdn.chunk_gdn import CHUNK_SIZE, build_gdn_chunks
from evo_infer.ops.norm import fused_add_rms_norm, rms_norm, rms_norm_gated
from evo_infer.engine.engine import LLMEngine
from evo_infer.engine.sequence import Sequence, SequenceStatus
from evo_infer.model.qwen import Qwen
from evo_infer.params import (
  Cache as CacheParams, DSpark, Model, Params, Runtime, Scheduler, Spec,
  SPEC_MODES,
)

def model_cfg():
  return Model(
    hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
    num_heads=4, num_kv_heads=2, head_dim=8, num_linear_kernel=4,
    num_linear_kq_heads=2, num_linear_v_heads=6, linear_head_dim=4, block=4,
    vocab_size=64, num_layers=4, selected_hidden_layers=(),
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
    )

  def engine(self, *, num_blocks=16, max_seqs=3):
    with patch("evo_infer.engine.engine.auto_num_blocks",
               return_value=num_blocks):
      return LLMEngine(
        self.model, params=self.params(max_seqs=max_seqs),
      )

  def test_layer_layout_matches_cache_and_budget(self):
    cases = (
      (1, 3, [0, 1, 2]),
      (3, 8, [2, 5]),
      (4, 9, [3, 7]),
      (5, 12, [4, 9]),
    )
    for block, count, full in cases:
      with self.subTest(block=block, num_layers=count):
        m = replace(self.model_cfg, block=block, num_layers=count)
        params = self.params(cfg=m)
        layers = Qwen(params).model.layers
        cache  = PagedCache(1, params)
        self.assertEqual(m.num_full_layers, len(full))
        self.assertEqual(m.num_gdn_layers, count - len(full))
        for i, layer in enumerate(layers):
          self.assertEqual(layer.is_full, i in full)
          self.assertEqual(cache.k_cache[i] is not None, i in full)
          self.assertEqual(cache.v_cache[i] is not None, i in full)
          self.assertEqual(cache.conv_state[i] is None, i in full)
          self.assertEqual(cache.recur_state[i] is None, i in full)

        gdn = cache.conv_buf.nbytes + cache.recur_buf.nbytes
        kv  = sum(
          cache.k_cache[i].nbytes + cache.v_cache[i].nbytes for i in full
        )
        self.assertEqual(gdn_state_bytes(params), gdn)
        params.runtime.device = torch.device("cuda:0")
        params.cache.gpu_memory_utilization = 1.0
        total = gdn + 7 * kv
        with patch.object(
          torch.cuda, "mem_get_info", return_value=(total, total),
        ):
          self.assertEqual(auto_num_blocks(params, 0, 0), 7)

  @torch.inference_mode()
  def test_model_eps_reaches_rms_norms_but_not_gdn_l2(self):
    eps    = 0.125
    params = self.params(cfg=replace(self.model_cfg, rms_norm_eps=eps))
    model  = Qwen(params)
    batch  = Batch.single(torch.tensor([1, 2, 3]), params)
    cache  = PagedCache(1, params)
    cache.reset_gdn(0)
    with (
      patch("evo_infer.utils.norm.rms_norm", wraps=rms_norm) as plain,
      patch(
        "evo_infer.model.decoder_block.fused_add_rms_norm",
        wraps=fused_add_rms_norm,
      ) as residual,
      patch(
        "evo_infer.ops.gdn.chunk_gdn.rms_norm_gated", wraps=rms_norm_gated,
      ) as gated,
      patch.object(F, "normalize", wraps=F.normalize) as l2,
    ):
      model(batch, cache, last_only=False)
    for op in (plain, residual, gated):
      self.assertEqual({c.args[-1] for c in op.call_args_list}, {eps})
    self.assertEqual({c.kwargs["eps"] for c in l2.call_args_list}, {1e-6})

  def test_full_attention_shares_one_rope_per_model(self):
    params = self.params(cfg=replace(self.model_cfg, num_layers=12))
    model  = Qwen(params)
    layers = model.model.layers
    rope   = layers[3].self_attn.rope
    self.assertIs(layers[7].self_attn.rope, rope)
    self.assertIs(layers[11].self_attn.rope, rope)
    self.assertIsNot(Qwen(params).model.layers[3].self_attn.rope, rope)
    self.assertFalse(any(".rope." in key for key in model.state_dict()))

  def test_gdn_only_model_skips_rope(self):
    params = self.params(cfg=replace(self.model_cfg, num_layers=2))
    with patch("evo_infer.model.qwen_model.RoPE") as rope:
      Qwen(params)
      rope.assert_not_called()

  def test_gdn_only_model_needs_logical_blocks_without_a_kv_drafter(self):
    m = replace(self.model_cfg, num_layers=2, block=4)
    params = self.params(max_seqs=3, block_size=4, cfg=m)
    params.runtime.max_tot_tokens = 9
    self.assertEqual(m.num_full_layers, 0)
    with patch("evo_infer.cache.batch.plan_attention") as plan:
      Batch.single(torch.tensor([1, 2]), params)
      plan.assert_not_called()
    params.runtime.device = torch.device("cuda:0")
    self.assertEqual(auto_num_blocks(params, 0, 0), 3 * 3)
    params.cache.gpu_memory_utilization = 1.0
    total = gdn_state_bytes(params) + 5 * 128
    with patch.object(torch.cuda, "mem_get_info", return_value=(total, total)):
      self.assertEqual(auto_num_blocks(params, 128, 0), 5)

  def test_auto_num_blocks_uses_free_cuda_memory(self):
    free, total = 3 << 30, 4 << 30
    params = Params(
      runtime=Runtime(device="cuda:0"),
      scheduler=Scheduler(max_seqs=2),
      cache=CacheParams(block_size=4, gpu_memory_utilization=0.5),
      model=self.model_cfg,
    )
    # One full attention layer and three GDN layers.
    gdn    = 3 * 2 * (40 * 3 * 2 + 6 * 4 * 4 * 4)
    block  = 2 * 4 * 16 * 2
    budget = int(total * 0.5) - (total - free) - gdn
    with patch.object(torch.cuda, "mem_get_info", return_value=(free, total)):
      self.assertEqual(auto_num_blocks(params, 0, 0), budget // block)
      self.assertEqual(
        auto_num_blocks(params, 128, 4096), (budget - 4096) // (block + 128),
      )
      self.assertEqual(auto_num_blocks(params, 0, budget), 1)

  def test_engine_accounts_for_one_snapshot_and_each_drafter(self):
    cfg = replace(self.model_cfg, selected_hidden_layers=(0, 1, 2, 3))
    params = self.params(max_seqs=2, block_size=4, cfg=cfg)
    params.runtime.max_tot_tokens = 128
    params.dspark = DSpark(
      normal_size=4, mix_size=16, num_layers=2, num_heads=4,
      num_kv_heads=2, head_dim=8, head_hidden=16, markov_rank=8,
    )
    cache    = PagedCache(1, params)
    snapshot = cache.conv_buf.nbytes + cache.recur_buf.nbytes
    sessions = 2 * 128 * 3 * 16 * 2
    block    = 2 * 2 * 4 * 2 * 8 * 2
    budgets = {
      "none":                (0,     0),
      "ngram":               (0,     snapshot),
      "copygen":             (0,     snapshot),
      "copy_locator":        (0,     snapshot + sessions),
      "dspark":              (block, snapshot),
      "copygen+dspark":      (block, snapshot),
      "copy_locator+dspark": (block, snapshot + sessions),
      "mix":                 (block, snapshot + sessions),
    }
    self.assertCountEqual(budgets, SPEC_MODES)
    for mode, (block_bytes, reserve_bytes) in budgets.items():
      with self.subTest(mode=mode):
        params.spec = Spec(mode=mode, locator_dim=16)
        with patch(
          "evo_infer.engine.engine.auto_num_blocks", return_value=16,
        ) as auto:
          LLMEngine(self.model, params)
        auto.assert_called_once_with(params, block_bytes, reserve_bytes)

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

  def test_step_outputs_for_chunked_prefill_and_ar(self):
    for temp in (0.0, 0.7):
      with self.subTest(temperature=temp):
        engine = self.engine()
        engine.params.runtime.temperature = temp
        engine.params.scheduler.max_batched_tokens = 4
        first = engine.add_request([2, 3], 2)
        other = engine.add_request([4, 5, 6], 2)
        scheduler = engine.scheduler
        with patch.object(
          scheduler, "postprocess", wraps=scheduler.postprocess,
        ) as post:
          engine.step()
          post.assert_called_once_with(
            [first, other], [first.gen_token_ids, []], True,
          )
          self.assertEqual(other.num_cached_tokens, 2)
          self.assertEqual(other.gen_token_ids, [])
          post.reset_mock()
          engine.step()
          post.assert_called_once_with([other], [other.gen_token_ids], True)
          post.reset_mock()
          engine.step()
          post.assert_called_once_with(
            [first, other], [first.gen_token_ids[1:], other.gen_token_ids[1:]],
            False,
          )
        self.assert_released(engine, 16, 3)

  def test_temperature_samples_only_ready_rows_once_per_step(self):
    engine = self.engine()
    engine.params.runtime.temperature = 0.7
    engine.params.scheduler.max_batched_tokens = 4
    seqs = [
      engine.add_request(prompt, 2)
      for prompt in ([1, 2, 3, 4, 5], [6, 7], [8, 9, 10])
    ]
    with patch.object(torch, "multinomial", wraps=torch.multinomial) as draw:
      rng = torch.get_rng_state()
      engine.step()
      draw.assert_not_called()
      self.assertTrue(torch.equal(torch.get_rng_state(), rng))

      engine.step()
      self.assertEqual([s.num_gen_tokens for s in seqs], [1, 1, 0])
      engine.step()
      self.assertEqual([s.num_gen_tokens for s in seqs], [1, 1, 1])
      engine.step()
      self.assertEqual([s.num_gen_tokens for s in seqs], [2, 2, 2])
    self.assertEqual(
      [call.args[0].size(0) for call in draw.call_args_list], [2, 1, 3],
    )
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

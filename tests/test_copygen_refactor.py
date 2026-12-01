import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import infer.model.constant as constant

# Set the miniature model dimensions before importing the modules
# that read them.
with patch.multiple(
  constant, hidden_size=32, intermediate_size=48, max_positions=128,
  rotary_dim=4, num_heads=4, num_kv_heads=2, head_dim=8,
  linear_num_kernel=4, linear_num_kq_heads=2,
  linear_num_v_heads=6, linear_head_dim=4,
  block=4, vocab_size=64, num_hidden_layers=4,
  qk_dim=8, v_dim=24, conv_dim=40,
  kv_shape=(2, 8), conv_shape=(40, 3), recur_shape=(6, 4, 4),
):
  import infer.model.qwen as qwen
  from copygen import MIN_COPY, MIN_MATCH, SuffixMatcher, generate_copygen
  from copygen import decoder as copygen_decoder
  from copygen.train import training_example
  from copy_locator import CopyLocator
  from copy_locator import decoder as locator_decoder
  from infer.cache.cache import Cache
  from infer.decode.sampling import SamplingParams
  from infer.decode.spec_decode import (
    DecodeStats, _build_prefix_tree, generate_with_copy,
  )
  from infer.decode.tree import build_tree_mask, build_tree_conv_idx

def fp32_cache(max_len):
  # Production caches store KV and conv buffers in BF16. Use FP32 here to
  # compare logits at a tighter tolerance; decode tests also use native BF16.
  cache = Cache(max_len, device="cpu")
  for name in ("k_cache", "v_cache"):
    buffers = getattr(cache, name)
    buffers[3] = buffers[3].float()
  cache.conv_buf = cache.conv_buf.float()
  cache.conv_state[:3] = cache.conv_buf.unbind()
  return cache

class ScriptedModel(nn.Module):
  def __init__(self, prompt, output):
    super().__init__()
    self.anchor = nn.Parameter(torch.zeros(()))
    self.register_buffer(
      "following", torch.tensor((prompt + output + [0])[1:]),
    )
    self.calls = []

  def forward(
    self, positions, input_ids, cache, *, logits_to_keep=0,
    return_hidden=False, hidden_layers=(), tree_parents=None,
  ):
    self.calls.append((input_ids.tolist(), tree_parents, hidden_layers))
    if tree_parents is None:
      cache.seq_len += len(input_ids)
    logits = torch.full((len(input_ids), qwen.vocab_size), -1000.0)
    logits.scatter_(1, self.following[positions, None], 0.0)
    if logits_to_keep:
      logits = logits[-logits_to_keep:]
    hidden = torch.zeros(len(input_ids), qwen.hidden_size)
    if hidden_layers:
      return logits, (hidden,) * len(hidden_layers)
    return (logits, hidden) if return_hidden else logits

class FixedHeads:
  def features(self, hidden, match_len):
    return hidden

  def trigger_head(self, feat):
    return torch.tensor([0.0, math.log(1.5)])  # P(copy) = 0.6

  def log_length(self, feat):
    return torch.tensor(1000.0)  # Would overflow exp without the budget guard.

class CopyGenRefactorTest(unittest.TestCase):
  def test_tree_helpers(self):
    paths = [[5, 6], [5, 6, 7], [5, 8], [5, 6, 7]]
    self.assertEqual(_build_prefix_tree(paths), (
      [5, 6, 7, 8], [-1, 0, 1, 0], [0, 1, 2, 1],
      [{6: 1, 8: 3}, {7: 2}, {}, {}],
    ))
    parents = [-1, 0, 1, -1, 2, 4, 3]
    mask = build_tree_mask(parents, 2, "cpu")
    self.assertEqual(mask.dtype, torch.bool)
    self.assertEqual(mask.shape, (7, 9))
    self.assertEqual([row.nonzero().flatten().tolist() for row in mask], [
      [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 5],
      [0, 1, 2, 3, 4, 6], [0, 1, 2, 3, 4, 6, 7], [0, 1, 5, 8],
    ])
    idx = build_tree_conv_idx(parents, 3, "cpu")
    self.assertEqual(idx.dtype, torch.long)
    self.assertEqual(idx.tolist(), [
      [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [0, 1, 2, 6],
      [3, 4, 5, 7], [4, 5, 7, 8], [1, 2, 6, 9],
    ])
    self.assertEqual(
      build_tree_conv_idx(parents, 0, "cpu").flatten().tolist(),
      list(range(7)),
    )

  @torch.inference_mode()
  def test_tree_logits_and_cache_isolation(self):
    torch.manual_seed(42)
    # Enabling chunking must not turn the tree recurrence into a linear scan.
    model = qwen.LLM(chunked_gdn=True).eval()
    paths = [[11, 12, 13, 14, 15], [11, 12, 16, 17], [11, 18, 19, 20]]
    nodes, parents, depths, children = _build_prefix_tree(paths)
    # No cache, in-cache scratch, and scratch overflow.
    for capacity in (None, 32, 7):
      with self.subTest(capacity=capacity):
        cache = None if capacity is None else fp32_cache(capacity)
        prefix = [3, 4] if cache is not None else []
        if cache is not None:
          model(torch.arange(len(prefix)), torch.tensor(prefix), cache)
          cache.is_prefill = False
          snapshot = cache.snapshot()
          kv_before = [
            buffers[3][:len(prefix)].clone()
            for buffers in (cache.k_cache, cache.v_cache)
          ]

        with (
          patch.object(
            qwen, "build_tree_mask", wraps=build_tree_mask,
          ) as mask,
          patch.object(
            qwen, "build_tree_conv_idx", wraps=build_tree_conv_idx,
          ) as idx,
        ):
          tree_logits = model(
            len(prefix) + torch.tensor(depths), torch.tensor(nodes), cache,
            tree_parents=parents,
          )
        self.assertEqual(mask.call_count, 1)
        self.assertEqual(idx.call_count, 1)
        if cache is not None:
          self.assertEqual((cache.seq_len, cache.is_prefill), snapshot[:2])
          self.assertTrue(torch.equal(cache.conv_buf, snapshot[2]))
          self.assertTrue(torch.equal(cache.recur_buf, snapshot[3]))
          kv_buffers = (cache.k_cache, cache.v_cache)
          for before, buffers in zip(kv_before, kv_buffers):
            self.assertEqual(len(buffers[3]), capacity)
            self.assertTrue(torch.equal(before, buffers[3][:len(prefix)]))

        for path in paths:
          if cache is not None:
            cache.restore(snapshot)
          logits = model(
            len(prefix) + torch.arange(len(path)), torch.tensor(path), cache,
          )
          indices = [0]
          for token in path[1:]:
            indices.append(children[indices[-1]][token])
          torch.testing.assert_close(
            tree_logits[indices], logits, atol=1e-4, rtol=1e-4,
          )

  def test_sampling_filters(self):
    logits = torch.tensor([0.50, 0.20, 0.15, 0.10, 0.05]).log()
    generator = torch.Generator().manual_seed(1234)
    initial = generator.get_state()
    self.assertEqual(SamplingParams(generator=generator).sample(logits), 0)
    self.assertTrue(torch.equal(initial, generator.get_state()))
    with patch("torch.multinomial", return_value=torch.tensor([1])) as sample:
      self.assertEqual(
        SamplingParams(
          temperature=1.0, top_k=3, top_p=0.8, generator=generator,
        ).sample(logits),
        1,
      )
      torch.testing.assert_close(
        sample.call_args.args[0], torch.tensor([5/7, 2/7, 0., 0., 0.]),
      )
      self.assertIs(sample.call_args.kwargs["generator"], generator)
    self.assertEqual(
      SamplingParams(
        temperature=0.8, top_p=1e-8, generator=generator,
      ).sample(logits),
      0,
    )

  def test_lossless_decode(self):
    torch.manual_seed(23)
    model = qwen.LLM().to(torch.bfloat16).eval()
    prompt, count = [2, 7, 9, 4], 16
    cache = Cache(len(prompt) + count, device="cpu")
    for temperature, top_k, top_p in ((0.0, 0, 1.0), (0.8, 12, 0.95)):
      ref_rng = torch.Generator().manual_seed(1234)
      reference = SamplingParams(temperature, top_k, top_p, ref_rng)
      expected = generate_with_copy(
        model, cache, prompt, count, sampling=reference,
      )
      for multi in (False, True):
        with self.subTest(temperature=temperature, multi=multi):
          def other(token):
            return (token + 1) % qwen.vocab_size

          def propose(history, hidden, next_id, budget):
            start = len(history) - len(prompt)
            self.assertEqual(history[len(prompt):], expected[:start])
            self.assertEqual(next_id, expected[start])
            if start == 8:
              return [next_id]
            if start == 9:
              # Filter before verification, not a zero-accept proposal.
              return [other(next_id)] * 5
            draft = expected[start : start + (budget if start == 10 else 5)]
            if start == 5:
              # Roll back after accepting two tokens.
              draft[2] = other(draft[2])
            if start == 10:
              draft += [63, 62]  # Discarded by the generation budget.
            if not multi:
              return draft
            alternative = [next_id, other(draft[1]), *draft[2:]]
            return [alternative, draft, draft[:2], draft, [other(next_id)]]

          rng = torch.Generator().manual_seed(1234)
          sampling = SamplingParams(temperature, top_k, top_p, rng)
          stats = DecodeStats(accepted_spans=[])
          with patch.object(model, "forward", wraps=model.forward) as forward:
            actual = generate_with_copy(
              model, cache, prompt, count, propose=propose,
              min_copy_len=1, stats=stats, sampling=sampling,
            )
          self.assertEqual(actual, expected)
          self.assertTrue(torch.equal(rng.get_state(), ref_rng.get_state()))
          self.assertEqual(cache.seq_len, len(prompt) + count)
          self.assertEqual(
            sum(
              c.kwargs.get("tree_parents") is not None
              for c in forward.call_args_list
            ),
            3 if multi else 0,
          )
          self.assertEqual(stats.steps, 8 if multi else 6)
          self.assertEqual(stats.rollbacks, 0 if multi else 1)
          self.assertEqual(stats.proposals, 4)
          self.assertEqual(stats.zero_accept_proposals, 0)
          self.assertEqual(stats.drafted_tokens, 30 if multi else 17)
          self.assertEqual(stats.accepted_tokens, 14)
          self.assertEqual(
            stats.accepted_spans, [(0, 5), (5, 2), (8, 1), (10, 6)],
          )

  def test_eos_truncates_drafts_and_stops_sampling(self):
    prompt, output = [1], [7, 2, 3, 4]
    model = ScriptedModel(prompt, output)
    cache = Cache(8, device="cpu")
    ref_rng, rng = (torch.Generator().manual_seed(1234) for _ in range(2))
    reference = SamplingParams(temperature=0.8, generator=ref_rng)
    sampling = SamplingParams(temperature=0.8, generator=rng)
    expected = generate_with_copy(
      model, cache, prompt, 7, (3, 55), sampling=reference,
    )
    for extra in ([], [[7, 6, 55, 9]]):
      with self.subTest(tree=bool(extra)):
        rng.manual_seed(1234)
        stats = DecodeStats()
        result = generate_with_copy(
          model, cache, prompt, 7, (3, 55), min_copy_len=1,
          propose=lambda *_: [[7, 2, 3, 9], [7, 2, 3, 10], *extra],
          sampling=sampling, stats=stats,
        )
        self.assertEqual(result, expected)
        self.assertEqual(result, [7, 2, 3])
        self.assertTrue(torch.equal(rng.get_state(), ref_rng.get_state()))
        self.assertEqual(stats.drafted_tokens, 5 if extra else 3)
        self.assertEqual(stats.accepted_tokens, 3)

  def test_suffix_matcher_segment_boundaries_and_self_copy(self):
    matcher = SuffixMatcher([8, 1])
    matcher.add_segment([2, 3], seg=1)
    self.assertEqual(matcher.lengths, {})
    matcher.append(1, seg=2)
    # Match ends at the prompt boundary.
    self.assertEqual(matcher.candidates(), [])
    matcher.append(2, seg=2)
    # [1, 2] straddles the source boundary.
    self.assertEqual(matcher.longest, 1)
    self.assertEqual(matcher.candidates(), [3])
    self.assertEqual(matcher.slice_draft(0, 99), [8, 1])
    self.assertEqual(matcher.slice_draft(2, 99), [2, 3])

    matcher = SuffixMatcher([7, 8, 9, 7, 8, 10])
    matcher.append(7, seg=1)
    matcher.append(8, seg=1)
    self.assertEqual(matcher.candidates(), [2, 5])
    self.assertEqual(matcher.candidates(max_cands=1), [2])
    matcher.append(9, seg=2)
    # [7, 8, 9] straddles the target boundary.
    self.assertEqual(matcher.longest, 1)

    matcher = SuffixMatcher()
    matcher.append(11)
    # Don't match the just-appended token against itself.
    self.assertEqual(matcher.longest, 0)
    for token in (12, 13, 11, 12):
      matcher.append(token)
    self.assertEqual(matcher.candidates(), [2])
    self.assertEqual(matcher.slice_draft(2, 99), [13, 11, 12])
    self.assertEqual(matcher.fallback(12), [1, 4])

  def test_generate_copygen_stages_fallback_and_trigger(self):
    pattern = [1, 2, 3, 4, 5]
    prompt = pattern + [50, 6, 55] + pattern + [51]
    output = pattern + [6, 11]
    for delimiter in (61, [60, 61]):
      with self.subTest(delimiter=delimiter):
        end = [delimiter] if isinstance(delimiter, int) else delimiter
        cot = pattern + [6, 60, 62] + end
        target = cot + output
        model = ScriptedModel(prompt, target)
        cache = Cache(len(prompt) + len(target), device="cpu")
        stats = DecodeStats()
        drafts = {}

        def observe_generate(*args, propose, **kwargs):
          def observe_propose(history, hidden, next_id, budget):
            result = propose(history, hidden, next_id, budget)
            drafts[len(history) - len(prompt)] = result
            return result
          return generate_with_copy(*args, propose=observe_propose, **kwargs)

        with (
          patch.object(
            copygen_decoder, "generate_with_copy",
            side_effect=observe_generate,
          ),
          patch.object(
            SuffixMatcher, "append", autospec=True,
            side_effect=SuffixMatcher.append,
          ) as append,
        ):
          tokens = generate_copygen(
            model, cache, FixedHeads(), prompt, len(target),
            cot_end_ids=delimiter, trigger_threshold=0.55, stats=stats,
          )
        self.assertEqual(tokens, target)
        self.assertGreater(stats.proposals, 0)
        indexed = [(c.args[1], c.args[2]) for c in append.call_args_list]
        self.assertGreater(len(indexed), len(cot))
        self.assertEqual(
          indexed,
          ([(t, 1) for t in cot] + [(t, 2) for t in output])[:len(indexed)],
        )
        # Suffix candidates start with 50/51, so use fallback.
        self.assertEqual(drafts[5][0][:2], [6, 55])
        # The earlier CoT is now a copy source (budget=2).
        self.assertIn([6, 60], drafts[len(cot) + 5])

        skipped = DecodeStats()
        self.assertEqual(
          generate_copygen(
            model, cache, FixedHeads(), prompt, len(target),
            cot_end_ids=delimiter, trigger_threshold=0.65, stats=skipped,
          ),
          target,
        )
        self.assertEqual(skipped.proposals, 0)
        self.assertEqual(skipped.zero_accept_proposals, 0)

  def test_decoders_forward_sampling(self):
    rng = torch.Generator().manual_seed(1234)
    sampling = SamplingParams(
      temperature=0.8, top_k=12, top_p=0.95, generator=rng,
    )
    for heads in (None, FixedHeads()):
      with patch.object(copygen_decoder, "generate_with_copy") as generate:
        generate_copygen(None, None, heads, [1], 2, sampling=sampling)
        self.assertIs(generate.call_args.kwargs["sampling"], sampling)

    locator = CopyLocator(
      d_model=qwen.hidden_size, d=8, d_span=4, min_copy=2,
    ).eval()
    with patch.object(locator_decoder, "generate_with_copy") as generate:
      locator_decoder.generate_copy_locator(
        None, None, locator, [1], 2, sampling=sampling,
      )
      self.assertIs(generate.call_args.kwargs["sampling"], sampling)

  def test_training_example_lengths_and_trigger_labels(self):
    pattern = [1, 2, 3, 4, 5]
    prompt, cot, output = pattern + [6, 7, 8], pattern + [6], [7, 8]
    ids, prompt_len, matched, lengths, gen_mask = training_example(
      dict(prompt_ids=prompt, cot_ids=cot, output_ids=output),
    )
    self.assertEqual(gen_mask, [True] * (len(cot) + len(output)))
    self.assertEqual(ids, prompt + cot + output[:-1])
    self.assertEqual(prompt_len, len(prompt))
    self.assertEqual(matched, [0, 1, 2, 3, 4, 5, 6, 1])
    self.assertEqual(lengths, [0, 5, 4, 3, 2, 1, 2, 1])
    self.assertEqual(
      [m >= MIN_MATCH and n >= MIN_COPY for m, n in zip(matched, lengths)],
      [False] * 5 + [True, True, False],
    )

    # Pick the best of multiple CoT starts, but never copy into output.
    example = training_example(
      dict(prompt_ids=[99], cot_ids=[1, 2, 1, 2, 3], output_ids=[1, 2, 3] * 2),
    )
    self.assertEqual(example[2:4], (
      [0, 0, 0, 1, 2, 0, 1, 2, 3, 1, 2], [0, 0, 0, 1, 0, 0, 2, 1, 0, 2, 1],
    ))
    # Output-to-output self-copy has only two visible source tokens at i=3.
    example = training_example(
      dict(prompt_ids=[9], cot_ids=[], output_ids=[1, 2] * 4),
    )
    self.assertEqual(
      example[2:4], ([0, 0, 0, 1, 2, 3, 4, 5], [0, 0, 0, 2, 2, 2, 2, 1]),
    )
    self.assertIsNone(
      training_example(dict(prompt_ids=[1], cot_ids=[], output_ids=[])),
    )

  def test_copy_locator_legacy_call(self):
    prompt, output = [7, 8, 9], [7, 8, 10]
    model = ScriptedModel(prompt, output)
    cache = Cache(len(prompt) + len(output), device="cpu")
    locator = CopyLocator(
      d_model=qwen.hidden_size, d=8, d_span=4, min_copy=2,
    ).eval()
    stats = DecodeStats()
    with patch.object(locator, "locate", return_value=(0, 2)) as locate:
      tokens = locator_decoder.generate_copy_locator(
        model, cache, locator, prompt, len(output), stats=stats,
      )
      self.assertEqual(tokens, output)
    locate.assert_called_once()
    self.assertEqual(stats.accepted_tokens, 2)
    self.assertEqual(
      [ids for ids, _, _ in model.calls], [prompt, [7, 8], [10]],
    )
    self.assertTrue(all(
      layers and parents is None for _, parents, layers in model.calls
    ))

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)

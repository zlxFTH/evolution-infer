import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer import dspark
from evo_infer.engine.drafter import _reserve
from evo_infer.engine.engine import LLMEngine
from evo_infer.engine.sequence import Sequence
from evo_infer.l_locator import LLocator
from evo_infer.mix import Mix, MixDraft, MixSession, propose_mix
from evo_infer.model.qwen import Qwen
from evo_infer.params import (
  Cache, DSpark, Mix as MixParams, Model, Params, Runtime, Scheduler, Spec,
)
from evo_infer.r_locator import RLocator
from evo_infer.utils.norm import RMSNorm, RMSNormGated

LAYERS = (0, 1, 2, 3)

def mix_params():
  return Params(
    runtime=Runtime(device="cpu"),
    model=Model(hidden_size=32, vocab_size=64, selected_hidden_layers=LAYERS),
    spec=Spec(locator_dim=16, min_copy=4),
    dspark=DSpark(
      normal_size=4, mix_size=16, num_layers=2, num_heads=4,
      num_kv_heads=2, head_dim=8, head_hidden=16, markov_rank=8,
    ),
    mix=MixParams(scan_chunk=16),
  )

def make_block_manager():
  params = Params(
    runtime=Runtime(device="cpu"),
    scheduler=Scheduler(max_seqs=4, max_batched_tokens=256),
    cache=Cache(block_size=256),
  )

  class DummyBM:
    def can_append(self, seq, n):
      return True

    def may_append(self, seq, n):
      pass

  return params, DummyBM()

class MixTest(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(13)
    self.params = mix_params()
    self.mix = Mix(self.params).eval()
    self.embed_tokens = torch.nn.Embedding(64, 32)
    self.lm_head = torch.nn.Linear(32, 64, bias=False)

  def test_drafter_eps_is_independent_of_target(self):
    self.params.model.rms_norm_eps = 0.125
    mix = Mix(self.params)
    for component in (mix.draft, mix.start, mix.end):
      eps = {
        norm.eps for norm in component.modules()
        if isinstance(norm, (RMSNorm, RMSNormGated))
      }
      self.assertEqual(eps, {1e-6})

  def _commit_kv(self, drafter, hiddens):
    n     = len(hiddens[0])
    bs    = drafter.params.cache.block_size
    pages = max(1, (n + bs - 1) // bs)
    cache = dspark.KVCache(pages, drafter)
    pos   = torch.arange(n, dtype=torch.long, device=hiddens[0].device)
    dspark.commit(drafter, cache, hiddens, pos, pos)
    return cache, list(range(pages)), n

  def _commit_mix(self, mix, tokens, seq):
    hiddens = tuple(torch.randn(len(tokens), 32) for _ in LAYERS)
    cache, btable, t = self._commit_kv(mix.draft, hiddens)
    sess = MixSession(mix, tokens, 16, cache)
    sess.l_sess.commit(tokens, hiddens)
    sess.r_sess.commit(hiddens)
    sess.t = t
    if seq is not None:
      seq.block_table = btable
    return sess

  def _commit_tokens(self, tokens, seq):
    return self._commit_mix(self.mix, tokens, seq)

  def test_load_components_from_standalone_models(self):
    ds = MixDraft(Params(
      model=Model(hidden_size=32, vocab_size=64, selected_hidden_layers=LAYERS),
      dspark=DSpark(
        normal_size=4, mix_size=16, num_layers=2, num_heads=4,
        num_kv_heads=2, head_dim=8, head_hidden=16, markov_rank=8,
      ),
    ))
    start = LLocator(self.params)
    end = RLocator(self.params)
    self.mix.load_components(ds, start, end)
    torch.testing.assert_close(
      self.mix.draft.mask_emb, ds.mask_emb,
    )
    torch.testing.assert_close(
      self.mix.draft.conf_head.net[0].weight,
      ds.conf_head.net[0].weight,
    )
    torch.testing.assert_close(
      self.mix.start.start_head.gate.weight, start.start_head.gate.weight,
    )
    torch.testing.assert_close(
      self.mix.end.stop_head.gate.weight, end.stop_head.gate.weight,
    )

  def test_unique_candidate_skips_mix_draft_forward(self):
    # Anchor token 9 appears only once before the visible window.
    tokens = [9, 1, 2, 3, 4, 5, 6, 7, 9]
    params, bm = make_block_manager()
    seq = Sequence(tokens, max_gen_tokens=16, params=params)
    sess = self._commit_tokens(tokens, seq)
    with (
      patch.object(self.mix.draft, "draft") as fwd,
      patch.object(
        self.mix.start, "locate", return_value=[(0, 3.0)],
      ),
      patch.object(self.mix.end, "locate_utility", return_value=(5, 4.0)),
    ):
      extras, _, _ = propose_mix(
        self.mix, self.embed_tokens, self.lm_head, {seq.seq_id: sess}, [seq],
        32, bm, _reserve, 0.0,
      )
    fwd.assert_not_called()
    self.assertEqual(extras[seq.seq_id], [1, 2, 3, 4, 5])

  def test_filtered_unique_survivor_skips_mix_draft_forward(self):
    # Two raw candidates at 0 and 6, but LLocator keeps only one above thresh.
    tokens = [9, 1, 2, 3, 4, 5, 9, 6, 7, 8, 9]
    params, bm = make_block_manager()
    seq = Sequence(tokens, max_gen_tokens=16, params=params)
    sess = self._commit_tokens(tokens, seq)
    with (
      patch.object(self.mix.draft, "draft") as fwd,
      patch.object(
        self.mix.start, "locate", return_value=[(0, 3.0)],
      ),
      patch.object(self.mix.end, "locate_utility", return_value=(5, 4.0)),
    ):
      extras, _, _ = propose_mix(
        self.mix, self.embed_tokens, self.lm_head, {seq.seq_id: sess}, [seq],
        32, bm, _reserve, 0.0,
      )
    fwd.assert_not_called()
    self.assertEqual(extras[seq.seq_id], [1, 2, 3, 4, 5])

  def test_decoupled_locator_and_draft_dims(self):
    params = Params(
      runtime=Runtime(device="cpu"),
      model=Model(hidden_size=32, vocab_size=64, selected_hidden_layers=LAYERS),
      spec=Spec(locator_dim=16, min_copy=4),
      dspark=DSpark(
        normal_size=4, mix_size=16, num_layers=2, num_heads=4,
        num_kv_heads=2, head_dim=6, head_hidden=16, markov_rank=8,
      ),
      mix=MixParams(scan_chunk=16),
    )
    mix = Mix(params).eval()
    tokens = [9, 1, 2, 3, 4, 5, 6, 7, 9]
    sess = self._commit_mix(mix, tokens, None)
    self.assertEqual(sess.l_sess.k.shape[-1], 2)
    self.assertEqual(sess.r_sess.x.shape[-1], 16)
    self.assertEqual(sess.d_cache.k[0].shape[2:], (2, 6))

  def test_long_copy_over_64_proposed_in_one_shot(self):
    span = [10 + (i % 7) for i in range(90)]
    tokens = [9] + span + [60, 61, 9]
    params, bm = make_block_manager()
    seq = Sequence(tokens, max_gen_tokens=120, params=params)
    sess = self._commit_tokens(tokens, seq)
    seen = [0]

    def stop_at_90(f):
      n = f.size(0)
      vals = f.new_full((n, 1), -10.0)
      pos = torch.arange(seen[0], seen[0] + n, device=f.device)
      vals[pos == 91] = 10.0
      seen[0] += n
      return vals

    with (
      patch.object(
        self.mix.start, "locate", return_value=[(0, 4.0)],
      ),
      patch.object(
        self.mix.draft, "verify_prefix",
        side_effect=lambda *a: torch.ones(a[3].numel() - 1),
      ),
      patch.object(self.mix.end.stop_head, "forward", side_effect=stop_at_90),
    ):
      extras, _, _ = propose_mix(
        self.mix, self.embed_tokens, self.lm_head, {seq.seq_id: sess}, [seq],
        120, bm, _reserve, 0.0,
      )
    self.assertEqual(len(extras[seq.seq_id]), 90)
    self.assertEqual(extras[seq.seq_id], span)

  def test_evaluate_branches_single_matches_verify_prefix(self):
    ctx_len = 6
    prefix = tuple(torch.randn(ctx_len, 32) for _ in LAYERS)
    cache, btable, t = self._commit_kv(self.mix.draft, prefix)
    branch = [3, 4, 5, 6, 7]
    pref_t = torch.tensor([1] + branch, dtype=torch.long)
    p_lin = self.mix.draft.verify_prefix(
      cache, btable, t, pref_t, self.embed_tokens, self.lm_head,
    )
    _, b_probs = self.mix.draft.evaluate_branches(
      cache, btable, t, 1, [branch], self.embed_tokens, self.lm_head,
    )
    torch.testing.assert_close(p_lin, b_probs[0], rtol=1e-4, atol=1e-4)

  def test_evaluate_branches_empty_and_shared_trie_cap(self):
    ctx_len = 6
    prefix = tuple(torch.randn(ctx_len, 32) for _ in LAYERS)
    cache, btable, t = self._commit_kv(self.mix.draft, prefix)
    # Empty tail branch must get -inf and never zero out valid branches.
    good_a = [3, 4, 5, 6]
    good_b = [7, 8, 9, 10]
    scores, b_probs = self.mix.draft.evaluate_branches(
      cache, btable, t, 1, [good_a, good_b, []],
      self.embed_tokens, self.lm_head,
    )
    self.assertTrue(torch.isneginf(scores[2]).item())
    self.assertTrue(torch.isfinite(scores[:2]).all().item())
    self.assertNotEqual(float(scores[0]), 0.0)
    self.assertEqual(b_probs[2].numel(), 0)
    # Two identical branches filling mix_size=16 must both get full 16 steps.
    same = list(range(10, 26))
    _, s_probs = self.mix.draft.evaluate_branches(
      cache, btable, t, 1, [same, same], self.embed_tokens, self.lm_head,
    )
    self.assertEqual(s_probs[0].numel(), 16)
    self.assertEqual(s_probs[1].numel(), 16)

  def test_multi_branch_disambiguation_and_lcp_truncation(self):
    # Candidates at pos 0 and 20 share 6 extra tokens [1..6] then branch.
    branch_a = [1, 2, 3, 4, 5, 6, 21, 22, 23, 24]
    branch_b = [1, 2, 3, 4, 5, 6, 31, 32, 33, 34]
    tokens = [9] + branch_a + [40] * 9 + [9] + branch_b + [41, 42, 9]
    params, bm = make_block_manager()
    seq = Sequence(tokens, max_gen_tokens=32, params=params)
    sess = self._commit_tokens(tokens, seq)
    # Force a 50/50 tie between pos 0 and pos 20 so Mix stops cleanly at LCP=6.
    ones = [torch.ones(len(branch_a)), torch.ones(len(branch_b))]
    with (
      patch.object(
        self.mix.start, "locate", return_value=[(0, 2.0), (20, 2.0)],
      ),
      patch.object(
        self.mix.draft, "evaluate_branches",
        return_value=(torch.tensor([0.0, 0.0]), ones),
      ),
      patch.object(
        self.mix.end.stop_head, "forward",
        side_effect=lambda f: f.new_full((f.size(0), 1), -10.0),
      ),
    ):
      extras, _, _ = propose_mix(
        self.mix, self.embed_tokens, self.lm_head, {seq.seq_id: sess}, [seq],
        32, bm, _reserve, 0.0,
      )
    self.assertEqual(extras[seq.seq_id], [1, 2, 3, 4, 5, 6])

  def test_verify_prefix_brakes_overshoot_and_rejects_false_positive(self):
    span = list(range(10, 26))
    tokens = [9] + span + [50, 9]
    params, bm = make_block_manager()
    seq = Sequence(tokens, max_gen_tokens=32, params=params)
    sess = self._commit_tokens(tokens, seq)

    # Overshoot brake: R would copy 16 tokens, verify_prefix drops at step 6.
    brake = torch.tensor([0.99] * 5 + [0.01] * 11)
    with (
      patch.object(self.mix.start, "locate", return_value=[(0, 4.0)]),
      patch.object(self.mix.draft, "verify_prefix", return_value=brake),
      patch.object(self.mix.draft, "draft") as fwd,
    ):
      extras, _, _ = propose_mix(
        self.mix, self.embed_tokens, self.lm_head, {seq.seq_id: sess}, [seq],
        32, bm, _reserve, 0.0,
      )
    fwd.assert_not_called()
    self.assertEqual(extras[seq.seq_id], span[:5])

    # False positive: verify_prefix collapses immediately -> fallback to Mode A.
    seq2 = Sequence(tokens, max_gen_tokens=32, params=params)
    sess2 = self._commit_tokens(tokens, seq2)
    dead = torch.full((16,), 0.02)
    with (
      patch.object(self.mix.start, "locate", return_value=[(0, 4.0)]),
      patch.object(self.mix.draft, "verify_prefix", return_value=dead),
      patch.object(
        self.mix.draft, "draft", wraps=self.mix.draft.draft,
      ) as fwd2,
    ):
      propose_mix(
        self.mix, self.embed_tokens, self.lm_head, {seq2.seq_id: sess2},
        [seq2], 32, bm, _reserve, 0.0,
      )
    fwd2.assert_called_once()

  def test_fallback_to_dspark_when_copy_misses(self):
    tokens = [1, 2, 3, 4, 5, 6]
    params, bm = make_block_manager()
    seq = Sequence(tokens, max_gen_tokens=16, params=params)
    sess = self._commit_tokens(tokens, seq)
    with patch.object(self.mix.draft, "draft",
                      wraps=self.mix.draft.draft) as fwd:
      propose_mix(
        self.mix, self.embed_tokens, self.lm_head, {seq.seq_id: sess}, [seq],
        16, bm, _reserve, 0.0,
      )
    fwd.assert_called_once()

  def test_mix_engine_matches_greedy_ar(self):
    cfg = Model(
      hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
      num_heads=4, num_kv_heads=2, head_dim=8, num_linear_kernel=4,
      num_linear_kq_heads=2, num_linear_v_heads=6, linear_head_dim=4, block=4,
      vocab_size=64, num_layers=4, selected_hidden_layers=LAYERS,
    )
    params = Params(
      runtime=Runtime(device="cpu"),
      scheduler=Scheduler(max_seqs=3, max_batched_tokens=32),
      cache=Cache(block_size=4),
      model=cfg,
    )
    model = Qwen(params).eval()
    prompts = [[1, 2, 3, 4, 5, 1, 2, 3], [6, 7], [8, 9, 10]]
    mix_params = Params(
      runtime=Runtime(device="cpu"),
      scheduler=Scheduler(max_seqs=3, max_batched_tokens=32),
      cache=Cache(block_size=4),
      model=cfg,
      spec=Spec(mode="mix"),
    )
    with (
      patch("evo_infer.engine.engine.auto_num_blocks", return_value=16),
      patch("evo_infer.engine.drafter.Mix", return_value=self.mix),
    ):
      ar = LLMEngine(model, params=params)
      mix_eng = LLMEngine(model, params=mix_params)
    self.assertEqual(
      mix_eng.generate(prompts, max_gen_tokens=8),
      ar.generate(prompts, max_gen_tokens=8),
    )

  def test_mix_loads_standalone_dspark_ckpt_and_varlen_conf(self):
    h = torch.randn(2, 2, 32)
    m = torch.randn(2, 2, 8)
    probs = self.mix.draft.conf_head(h, m)
    self.assertEqual(probs.shape, (2, 2))
    cfg = Model(
      hidden_size=32, intermediate_size=48, max_positions=128, rotary_dim=4,
      num_heads=4, num_kv_heads=2, head_dim=8, num_linear_kernel=4,
      num_linear_kq_heads=2, num_linear_v_heads=6, linear_head_dim=4, block=4,
      vocab_size=64, num_layers=4, selected_hidden_layers=LAYERS,
    )
    dspark_cfg = DSpark(
      normal_size=4, mix_size=16, num_layers=2, num_heads=4,
      num_kv_heads=2, head_dim=8, head_hidden=16, markov_rank=8,
    )
    ds = MixDraft(Params(model=cfg, dspark=dspark_cfg)).eval()
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
      torch.save(ds.state_dict(), tmp.name)
      mix_params = Params(
        runtime=Runtime(device="cpu", dtype=torch.float32),
        scheduler=Scheduler(max_seqs=2, max_batched_tokens=32),
        cache=Cache(block_size=4),
        model=cfg,
        spec=Spec(mode="mix", locator_dim=16, dspark_ckpt=tmp.name),
        dspark=dspark_cfg,
      )
      model = Qwen(mix_params).eval()
      with patch("evo_infer.engine.engine.auto_num_blocks", return_value=16):
        eng = LLMEngine(model, mix_params)
    torch.testing.assert_close(
      eng.drafter.model.draft.mask_emb, ds.mask_emb,
    )

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)

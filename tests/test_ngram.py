import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from evo_infer.engine.drafter import NGramDrafter
from evo_infer.engine.sequence import Sequence
from evo_infer.ngram import NGram

PROMPT = [1, 2, 3, 4, 1, 2, 3, 5, 1, 2]

class NGramTest(unittest.TestCase):
  def test_prompt_lookup_proposes_recent_suffix(self):
    session = NGram(ngram_size=3, draft_len=3)
    session.commit(PROMPT)
    self.assertEqual(len(session.tokens), len(PROMPT))
    self.assertEqual(session.propose(3, 5), [5, 1, 2])
    self.assertEqual(session.propose(3, 1), [5])
    self.assertEqual(session.propose(3, 0), [])
    self.assertEqual(session.propose(9, 5), [])

  def test_history_shorter_than_ngram_and_unigram(self):
    session = NGram(3, 16)
    self.assertEqual(session.propose(1, 4), [])
    session.commit([1])
    session.commit([2])
    self.assertEqual(session.propose(3, 4), [])
    unigram = NGram(ngram_size=1, draft_len=2)
    unigram.commit([5, 7, 5, 7, 5])
    self.assertEqual(unigram.propose(5, 4), [7, 5])

class NGramDrafterTest(unittest.TestCase):
  def setUp(self):
    params = Mock()
    params.runtime.max_gen_tokens = 8
    self.seq = Sequence(PROMPT, 8, params)
    self.block_manager = Mock()
    self.block_manager.can_append.return_value = True

  def test_commit_and_propose_reserves_extra_tokens(self):
    drafter = NGramDrafter(ngram_size=3, draft_len=3)
    drafter.commit([self.seq], None, None, [(0, len(PROMPT))], None)
    self.seq.append_token(3)
    extras, probs, budget = drafter.propose(
      [self.seq], 10, self.block_manager, 0.0,
    )
    self.assertEqual(extras, {self.seq.seq_id: [5, 1, 2]})
    self.assertEqual(probs, {})
    self.assertEqual(self.seq.token_ids[-3:], [5, 1, 2])
    self.assertEqual(self.seq.num_scheduled_tokens, 4)
    self.assertEqual(budget, 7)
    self.block_manager.may_append.assert_called_once()

  def test_drop_and_prune_clear_states(self):
    drafter = NGramDrafter(ngram_size=3, draft_len=3)
    drafter.commit([self.seq], None, None, [(0, len(PROMPT))], None)
    self.assertTrue(drafter.states)
    drafter.prune({999})
    self.assertFalse(drafter.states)
    drafter.commit([self.seq], None, None, [(0, len(PROMPT))], None)
    drafter.drop(self.seq.seq_id)
    self.assertFalse(drafter.states)

if __name__ == "__main__":
  torch.set_num_threads(1)
  unittest.main(verbosity=2)

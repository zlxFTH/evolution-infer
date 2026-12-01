import torch

from infer.decode.spec_decode import generate_with_copy
from .automaton import SuffixAutomaton

def generate_sam(
  model, cache, prompt_ids, max_new_tokens, eos_token_id=None,
  *, min_match=1, draft_len=10, sampling=None, stats=None,
):
  """Draft from the continuation of an online suffix match."""
  prompt = (
    prompt_ids.tolist() if torch.is_tensor(prompt_ids) else list(prompt_ids)
  )
  sam = SuffixAutomaton()
  for tok in prompt:
    sam.extend(tok)
  pos = len(prompt)

  def propose(history, _hidden, next_id, budget):
    nonlocal pos
    for tok in history[pos:]:
      sam.step_and_extend(tok)
    pos = len(history)
    start = sam.endpos
    if sam.match_len >= min_match and start < pos and history[start] == next_id:
      return history[start : min(start + draft_len, pos, start + budget)]
    return []

  return generate_with_copy(
    model, cache, prompt, max_new_tokens, eos_token_id,
    propose=propose, min_copy_len=1, sampling=sampling, stats=stats,
  )

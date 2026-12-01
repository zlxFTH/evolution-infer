import torch

from infer.decode.spec_decode import generate_with_copy
from .common import HIDDEN_LAYERS

@torch.inference_mode()
def generate_copy_locator(
  model, cache, locator, prompt_ids, max_new_tokens, eos_token_id=None,
  *, cot_end_ids=(), sampling=None, stats=None, **locator_kwargs,
):
  """Generate new tokens with a version-specific copy proposal session."""
  if max_new_tokens <= 0:
    return []
  session = locator.new_session(
    prompt_ids, max_new_tokens, cot_end_ids=cot_end_ids, **locator_kwargs,
  )
  return generate_with_copy(
    model, cache, prompt_ids, max_new_tokens, eos_token_id,
    propose=session.propose, commit=session.commit, hidden_layers=HIDDEN_LAYERS,
    min_copy_len=locator.min_copy, stats=stats, sampling=sampling,
  )

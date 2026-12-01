from infer.decode.spec_decode import generate_with_copy

def generate_pld(
  model, cache, prompt_ids, max_new_tokens, eos_token_id=None,
  *, max_ngram=5, min_ngram=1, draft_len=10, sampling=None, stats=None,
):
  """Draft from an earlier occurrence of the current history suffix."""
  def propose(history, _hidden, next_id, budget):
    for n in range(min(max_ngram, len(history)), min_ngram - 1, -1):
      suffix = history[-n:]
      for start in range(n, len(history)):
        if history[start] == next_id and history[start - n : start] == suffix:
          return history[start : start + min(draft_len, budget)]
    return []

  return generate_with_copy(
    model, cache, prompt_ids, max_new_tokens, eos_token_id,
    propose=propose, min_copy_len=1, sampling=sampling, stats=stats,
  )

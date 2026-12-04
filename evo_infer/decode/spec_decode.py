from dataclasses import dataclass
from time import perf_counter

import torch

@dataclass
class DecodeStats:
  steps: int = 0
  proposals: int = 0
  drafted_tokens: int = 0
  accepted_tokens: int = 0
  prefill_seconds: float = 0.0
  accepted_spans: list[tuple[int, int]] | None = None
  rollbacks: int = 0  # Actual cache restores; tree verification is read-only.
  zero_accept_proposals: int = 0

def _build_prefix_tree(
  cands: list[list[int]],
) -> tuple[list[int], list[int], list[int], list[dict[int, int]]]:
  """Merge candidates with a shared root, placing parents before children."""
  node_tokens, tree_parents, node_depths, children = (
    [cands[0][0]], [-1], [0], [{}],
  )
  for cand in cands:
    cur = 0
    for depth, tok in enumerate(cand[1:], 1):
      child = children[cur].get(tok)
      if child is None:
        child = children[cur][tok] = len(node_tokens)
        node_tokens.append(tok)
        tree_parents.append(cur)
        node_depths.append(depth)
        children.append({})
      cur = child
  return node_tokens, tree_parents, node_depths, children

@torch.inference_mode()
def generate_with_copy(
  model, cache, prompt_ids, max_new_tokens, eos_token_id=None,
  *, propose=None, commit=None, hidden_layers=(), min_copy_len=5, stats=None,
):
  if max_new_tokens <= 0:
    return []
  history = (
    prompt_ids.tolist() if torch.is_tensor(prompt_ids) else list(prompt_ids)
  )
  if not history:
    raise ValueError("prompt_ids must not be empty")
  prompt_len = len(history)
  stop_ids = (
    {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
  )
  device = next(model.parameters()).device

  def forward(ids, verify=False):
    ids = torch.as_tensor(ids, dtype=torch.long, device=device)
    positions = torch.arange(
      cache.seq_len, cache.seq_len + len(ids), device=device,
    )
    if stats is not None and not cache.is_prefill:
      stats.steps += 1
    return model(
      positions, ids, cache, return_hidden=True, hidden_layers=hidden_layers,
      logits_to_keep=0 if verify else 1,
    )

  cache.reset()
  prefill_start = perf_counter() if stats is not None else None
  logits, hidden = forward(history)
  cache.is_prefill = False
  if commit is not None:
    commit(history, hidden)
  if stats is not None:
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    stats.prefill_seconds += perf_counter() - prefill_start

  while len(history) - prompt_len < max_new_tokens:
    next_id = logits[-1].argmax().item()
    budget = max_new_tokens - (len(history) - prompt_len)
    raw = (
      propose(history, hidden, next_id, budget)
      if propose is not None and budget >= min_copy_len else []
    )
    raw_cands = (
      raw if raw and isinstance(raw[0], list) else ([raw] if raw else [])
    )
    cands = []
    for cand in raw_cands:
      cand = cand[:budget]
      stop = next(
        (i + 1 for i, tok in enumerate(cand) if tok in stop_ids), len(cand),
      )
      cand = cand[:stop]
      if (
        cand and len(cand) >= min_copy_len
        and cand[0] == next_id and cand not in cands
      ):
        cands.append(cand)

    if not cands:
      emitted = [next_id]
      logits, hidden = forward(emitted)
    elif len(cands) == 1:
      draft = cands[0]
      drafted, accepted = len(draft), 1
      if drafted == 1:
        emitted = [next_id]
        logits, hidden = forward(emitted)
      else:
        snapshot = cache.snapshot()
        trial_logits, trial_hidden = forward(draft, verify=True)
        for accepted, token in enumerate(draft[1:], 1):
          correction = trial_logits[accepted - 1].argmax().item()
          if correction != token:
            cache.restore(snapshot)
            if stats is not None:
              stats.rollbacks += 1
            emitted = draft[:accepted] + [correction]
            logits, hidden = forward(emitted)
            break
        else:
          accepted = drafted
          emitted, logits, hidden = draft, trial_logits, trial_hidden
    else:
      node_tokens, tree_parents, node_depths, children = (
        _build_prefix_tree(cands)
      )
      positions = cache.seq_len + torch.tensor(
        node_depths, dtype=torch.long, device=device,
      )
      if stats is not None:
        stats.steps += 1
      tree_logits = model(
        positions,
        torch.as_tensor(node_tokens, dtype=torch.long, device=device),
        cache, logits_to_keep=0, tree_parents=tree_parents,
      )
      cur = 0
      drafted, accepted = len(node_tokens), 1
      emitted = [next_id]
      while children[cur]:
        token = tree_logits[cur].argmax().item()
        emitted.append(token)
        child = children[cur].get(token)
        if child is None:
          break
        accepted += 1
        cur = child
      logits, hidden = forward(emitted)

    if cands and stats is not None:
      stats.proposals += 1
      stats.drafted_tokens += drafted
      stats.accepted_tokens += accepted
      if stats.accepted_spans is not None:
        stats.accepted_spans.append((len(history) - prompt_len, accepted))

    history.extend(emitted)
    if emitted[-1] in stop_ids:
      break
    if commit is not None and len(history) - prompt_len < max_new_tokens:
      commit(emitted, hidden)

  return history[prompt_len:]

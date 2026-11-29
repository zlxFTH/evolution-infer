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


def _sample_token(logits_1d, temperature=0.0, top_k=0, top_p=1.0, generator=None) -> int:
  if temperature <= 0.0:
    return logits_1d.argmax().item()
  logits = logits_1d.float() / temperature
  if 0 < top_k < logits.numel():
    values, indices = logits.topk(top_k)
    logits = torch.full_like(logits, -torch.inf).scatter_(0, indices, values)
  if 0.0 < top_p < 1.0:
    values, indices = logits.sort(descending=True)
    probs = values.softmax(dim=-1)
    logits.scatter_(0, indices, values.masked_fill(probs.cumsum(dim=-1) - probs >= top_p, -torch.inf))
  probs = logits.softmax(dim=-1)
  return torch.multinomial(probs, num_samples=1, generator=generator).item()


def _build_prefix_tree(cands: list[list[int]]) -> tuple[list[int], list[int], list[int], list[dict[int, int]]]:
  """合并首 token 相同的非空候选列表；父节点总是先于子节点。"""
  node_tokens, tree_parents, node_depths, children = [cands[0][0]], [-1], [0], [{}]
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
  temperature=0.0, top_k=0, top_p=1.0, generator=None,
):
  if max_new_tokens <= 0:
    return []
  history = prompt_ids.tolist() if torch.is_tensor(prompt_ids) else list(prompt_ids)
  if not history:
    raise ValueError("prompt_ids must not be empty")
  prompt_len = len(history)
  stop_ids = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
  device = next(model.parameters()).device

  def forward(ids, verify=False):
    ids = torch.as_tensor(ids, dtype=torch.long, device=device)
    positions = torch.arange(cache.seq_len, cache.seq_len + len(ids), device=device)
    if stats is not None and not cache.is_prefill:
      stats.steps += 1
    return model(positions, ids, cache, return_hidden=True, hidden_layers=hidden_layers,
                 logits_to_keep=0 if verify else 1)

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

  def sample(row):
    return _sample_token(row, temperature, top_k, top_p, generator)

  while len(history) - prompt_len < max_new_tokens:
    next_id = sample(logits[-1])
    budget = max_new_tokens - (len(history) - prompt_len)
    raw = propose(history, hidden, next_id, budget) if propose is not None and budget >= min_copy_len else []
    raw_cands = raw if raw and isinstance(raw[0], list) else ([raw] if raw else [])
    cands = []
    for cand in raw_cands:
      cand = cand[:budget]
      stop = next((i + 1 for i, tok in enumerate(cand) if tok in stop_ids), len(cand))
      cand = cand[:stop]
      if cand and len(cand) >= min_copy_len and cand[0] == next_id and cand not in cands:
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
        for i in range(drafted - 1):
          bonus = sample(trial_logits[i])
          if bonus != draft[i + 1]:
            break
          accepted += 1
        if accepted == drafted:
          emitted, logits, hidden = draft, trial_logits, trial_hidden
        else:
          cache.restore(snapshot)
          emitted = draft[:accepted] + [bonus]
          logits, hidden = forward(emitted)
    else:
      node_tokens, tree_parents, node_depths, children = _build_prefix_tree(cands)
      positions = cache.seq_len + torch.tensor(node_depths, dtype=torch.long, device=device)
      if stats is not None:
        stats.steps += 1
      tree_logits = model(
        positions, torch.as_tensor(node_tokens, dtype=torch.long, device=device), cache,
        logits_to_keep=0, tree_parents=tree_parents,
      )
      cur, bonus = 0, None
      accepted_tokens = [next_id]
      # 只采样将要提交的 token；叶子上的下一次抽样留给外层循环。
      while children[cur]:
        token = sample(tree_logits[cur])
        child = children[cur].get(token)
        if child is None:
          bonus = token
          break
        accepted_tokens.append(token)
        cur = child
      drafted, accepted = len(node_tokens), len(accepted_tokens)
      emitted = accepted_tokens if bonus is None else accepted_tokens + [bonus]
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

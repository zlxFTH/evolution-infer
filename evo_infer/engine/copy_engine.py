import math
from collections import deque

import torch

from ..copy_locator import HIDDEN_LAYERS
from ..copygen import MIN_COPY, MIN_MATCH, SuffixMatcher
from ..dspark.verify import verify_draft
from ..model import constant
from .engine import LLMEngine
from .sequence import Sequence, SequenceStatus

class _CopyGenState:
  min_copy = MIN_COPY

  def __init__(
    self, heads, prompt_ids, cot_end_ids=(), trigger_threshold=0.5,
  ):
    self.heads = heads
    self.prompt_len = len(prompt_ids)
    self.matcher = SuffixMatcher(prompt_ids, seg=0)
    self.ends = (
      (cot_end_ids,) if isinstance(cot_end_ids, int) else tuple(cot_end_ids)
    )
    self.tail = deque(maxlen=len(self.ends))
    self.stage = 1 if self.ends else 2
    self.threshold = trigger_threshold
    self.last_hidden = None

  def commit(self, ids, hidden, start):
    for tok in ids[max(0, self.prompt_len - start):]:
      self.matcher.append(tok, self.stage)
      if self.stage == 1:
        self.tail.append(tok)
        if tuple(self.tail) == self.ends:
          self.stage = 2
    self.last_hidden = hidden

  def propose(self, history, next_id, budget):
    matcher = self.matcher
    if matcher.longest < MIN_MATCH:
      return []
    starts = [s for s in matcher.candidates() if matcher.tokens[s] == next_id]
    if not starts:
      starts = matcher.fallback(next_id)
    if not starts:
      return []
    feat = self.heads.features(self.last_hidden, matcher.longest)
    prob = torch.softmax(self.heads.trigger_head(feat).float(), -1)[..., 1]
    if prob.item() < self.threshold:
      return []
    log_len = self.heads.log_length(feat).item()
    length = budget if log_len >= math.log(budget) else max(
      1, math.floor(math.exp(log_len)),
    )
    return matcher.slice_draft(starts[0], min(length, budget))

class CopyEngine(LLMEngine):
  """Speculative decode with copy_locator or copygen proposals."""

  def __init__(self, model, draft, drafter, **draft_kwargs):
    super().__init__(model)
    if draft not in ("copy_locator", "copygen"):
      raise ValueError(f"unsupported draft: {draft!r}")
    self.draft = draft
    self.drafter = drafter
    self.draft_kwargs = draft_kwargs
    self.states = {}

  def _make_state(self, seq: Sequence):
    if self.draft == "copy_locator":
      return self.drafter.new_session(
        seq.token_ids, seq.max_tokens, **self.draft_kwargs,
      )
    return _CopyGenState(self.drafter, seq.token_ids, **self.draft_kwargs)

  def _commit_state(self, seq, hidden, start, end):
    cached = seq.num_cached_tokens
    ids = seq.token_ids[cached:cached + end - start]
    state = self.states[seq.seq_id]
    if self.draft == "copy_locator":
      state.commit(ids, tuple(layer[start:end] for layer in hidden))
    else:
      state.commit(ids, hidden[end - 1], cached)

  def _forward(self, seqs, is_prefill, logits_to_keep):
    positions, ids, ctx = self._pack(seqs, is_prefill)
    kwargs = (
      {"hidden_layers": HIDDEN_LAYERS} if self.draft == "copy_locator"
      else {"return_hidden": True}
    )
    logits, hidden = self.model(
      positions, ids, self.cache, batch_ctx=ctx,
      logits_to_keep=logits_to_keep, **kwargs,
    )
    return logits, hidden, ctx.cu_seqlens_q

  def _prefill(self, seqs):
    logits, hidden, offsets = self._forward(seqs, True, 1)
    tokens = []
    for i, seq in enumerate(seqs):
      start, end = offsets[i:i + 2]
      if seq.seq_id not in self.states:
        self.states[seq.seq_id] = self._make_state(seq)
      self._commit_state(seq, hidden, start, end)
      done = seq.num_cached_tokens + seq.num_scheduled_tokens
      tokens.append(
        logits[i].argmax().item() if done == seq.num_tokens else None,
      )
    self.scheduler.postprocess(seqs, tokens, True)

  def _propose(self, seq, state, last, budget):
    history = seq.token_ids[:-1]
    if self.draft == "copy_locator":
      return state.propose(history, None, last, budget)
    return state.propose(history, last, budget)

  def _reserve(self, seqs):
    extras, slots = {}, []
    budget = self.scheduler.max_num_batched_tokens - len(seqs)
    for seq in seqs:
      state = self.states[seq.seq_id]
      last = seq.token_ids[-1]
      remaining = seq.max_tokens - seq.num_completion_tokens
      draft = self._propose(seq, state, last, remaining)
      min_copy = getattr(
        state, "min_copy", getattr(self.drafter, "min_copy", MIN_COPY),
      )
      extra = []
      if len(draft) >= min_copy and draft[0] == last:
        length = min(budget, remaining - 1)
        extra = draft[1:1 + max(0, length)]
        while not self.block_manager.can_append(seq, len(extra)):
          extra.pop()
      if extra:
        self.block_manager.may_append(seq, len(extra))
        seq.append_tokens(extra)
        seq.num_scheduled_tokens = len(extra) + 1
        budget -= len(extra)
        slots.append(seq.gdn_slot)
      extras[seq.seq_id] = extra
    return extras, slots

  def _decode(self, seqs):
    extras, slots = self._reserve(seqs)
    snap = self.cache.snapshot_gdn(slots) if slots else None
    slot_index = {slot: i for i, slot in enumerate(slots)}
    logits, hidden, offsets = self._forward(seqs, False, 0)
    emitted, replay = [], []
    for i, seq in enumerate(seqs):
      start, end = offsets[i:i + 2]
      extra = extras[seq.seq_id]
      output, accepted = verify_draft(logits[start:end], extra)
      emitted.append(output)
      seq.num_scheduled_tokens = accepted + 1
      if accepted == len(extra):
        self._commit_state(seq, hidden, start, start + accepted + 1)
      else:
        del seq.token_ids[seq.num_cached_tokens + accepted + 1:]
        replay.append(seq)
    # Release verification logits before projecting the replay batch.
    del logits, hidden
    if replay:
      replay_slots = [seq.gdn_slot for seq in replay]
      indices = [slot_index[slot] for slot in replay_slots]
      self.cache.restore_gdn(
        replay_slots, tuple(s[:, indices] for s in snap),
      )
      _, hidden, offsets = self._forward(replay, False, 0)
      for seq, end in zip(replay, offsets[1:]):
        start = end - seq.num_scheduled_tokens
        self._commit_state(seq, hidden, start, end)
    self._commit(seqs, emitted)

  def _commit(self, seqs, emitted):
    final_tokens = []
    for seq, output in zip(seqs, emitted):
      # The accepted prefix is already in token_ids. Stop at the first EOS,
      # which may be in that prefix rather than the correction/bonus token.
      for i, tok in enumerate(output):
        if tok == constant.eos_token_id:
          del seq.token_ids[seq.num_cached_tokens + 1 + i:]
          break
      final_tokens.append(tok)
    self.scheduler.postprocess(seqs, final_tokens, False)
    for seq in seqs:
      # A rejected suffix can have occupied entirely unused KV pages.
      keep = (seq.num_cached_tokens + self.block_size - 1) // self.block_size
      self.block_manager.free_block_ids.extend(seq.block_table[keep:])
      del seq.block_table[keep:]

  @torch.inference_mode()
  def step(self) -> list[Sequence]:
    seqs, is_prefill = self.scheduler.schedule()
    running = {seq.seq_id for seq in self.scheduler.running}
    for seq_id in self.states.keys() - running:
      del self.states[seq_id]
    if not seqs:
      if not self.scheduler.is_finished():
        raise RuntimeError("cannot extend a sequence: KV cache is too small")
      return []
    if is_prefill:
      self._prefill(seqs)
    else:
      self._decode(seqs)
    finished = [seq for seq in seqs if seq.status is SequenceStatus.FINISHED]
    for seq in finished:
      del self.states[seq.seq_id]
    return finished

import math
from collections import deque

import torch

from .. import copy_locator
from ..copygen import MIN_COPY, MIN_MATCH, SuffixMatcher
from ..dspark.scheduler import ConfidenceScheduler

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

class CopyDrafter:
  """Copy proposals from a locator session or copygen suffix matcher."""

  def __init__(self, model):
    self.model = model
    self.is_locator = hasattr(model, "new_session")
    self.need_final_hidden = not self.is_locator
    self.states = {}

  @property
  def hidden_layers(self):
    return copy_locator.HIDDEN_LAYERS if self.is_locator else ()

  def commit(self, seq, hidden, by_layer, start, end):
    if seq.seq_id not in self.states:
      self.states[seq.seq_id] = (
        self.model.new_session(seq.token_ids, seq.max_tokens)
        if self.is_locator else _CopyGenState(self.model, seq.token_ids)
      )
    cached = seq.num_cached_tokens
    ids = seq.token_ids[cached:cached + end - start]
    state = self.states[seq.seq_id]
    if self.is_locator:
      state.commit(
        ids, tuple(by_layer[i][start:end] for i in self.hidden_layers),
      )
    else:
      state.commit(ids, hidden[end - 1], cached)

  def propose(self, seqs, budget, block_manager):
    extras = {}
    for seq in seqs:
      state = self.states[seq.seq_id]
      last = seq.token_ids[-1]
      remaining = seq.max_tokens - seq.num_completion_tokens
      draft = (
        state.propose(seq.token_ids[:-1], None, last, remaining)
        if self.is_locator
        else state.propose(seq.token_ids[:-1], last, remaining)
      )
      min_copy = getattr(
        state, "min_copy", getattr(self.model, "min_copy", MIN_COPY),
      )
      if len(draft) >= min_copy and draft[0] == last:
        extra = draft[1:1 + max(0, min(budget, remaining - 1))]
        while not block_manager.can_append(seq, len(extra)):
          extra.pop()
        if extra:
          block_manager.may_append(seq, len(extra))
          seq.append_tokens(extra)
          seq.num_scheduled_tokens = len(extra) + 1
          budget -= len(extra)
          extras[seq.seq_id] = extra
    return extras, budget

  def prune(self, running: set[int]):
    for seq_id in self.states.keys() - running:
      del self.states[seq_id]

  def drop(self, seq_id: int):
    self.states.pop(seq_id, None)

class DSparkDrafter:
  """DSpark proposals conditioned on the last cached anchor hidden states."""

  def __init__(self, model, conf_scheduler=None):
    self.model = model
    self.conf_scheduler = conf_scheduler or ConfidenceScheduler()
    self.need_final_hidden = False
    self.anchor_hiddens = {}

  @property
  def hidden_layers(self):
    return self.model.cfg.hidden_layers

  def commit(self, seq, hidden, by_layer, start, end):
    self.anchor_hiddens[seq.seq_id] = tuple(
      by_layer[i][end - 1].clone() for i in self.hidden_layers
    )

  def propose(self, seqs, lm_head, budget, block_manager, device):
    layers = zip(*(self.anchor_hiddens[seq.seq_id] for seq in seqs))
    hiddens = tuple(torch.stack(layer) for layer in layers)
    tokens = torch.tensor(
      [seq.token_ids[-1] for seq in seqs], device=device,
    )
    drafts, conf_probs = self.model.draft(hiddens, tokens, lm_head)
    max_lens = [
      seq.max_tokens - seq.num_completion_tokens - 1 for seq in seqs
    ]
    lengths = self.conf_scheduler.schedule(conf_probs, max_lens)
    extras = {}
    for seq, draft, length in zip(seqs, drafts, lengths):
      length = min(length, budget)
      while not block_manager.can_append(seq, length):
        length -= 1
      if length:
        block_manager.may_append(seq, length)
        seq.append_tokens(draft[:length])
        seq.num_scheduled_tokens = length + 1
        budget -= length
        extras[seq.seq_id] = draft[:length]
    return extras, budget

  def prune(self, running: set[int]):
    for seq_id in self.anchor_hiddens.keys() - running:
      del self.anchor_hiddens[seq_id]

  def drop(self, seq_id: int):
    self.anchor_hiddens.pop(seq_id, None)

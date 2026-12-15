from collections import deque

from .sequence import SequenceStatus

class Scheduler:
  def __init__(self, params, block_manager):
    self.params = params
    self.block_manager = block_manager
    self.waiting = deque()
    self.running = deque()

  def add(self, seq):
    self.waiting.append(seq)

  def is_finished(self):
    return not (self.waiting or self.running)

  def schedule(self):
    batch = []
    budget = self.params.scheduler.max_batched_tokens
    blocks = self.block_manager
    while (
      self.waiting and budget
      and len(self.running) < self.params.scheduler.max_seqs
    ):
      seq = self.waiting[0]
      if seq.gdn_id == -1:
        if not blocks.can_alloc(seq):
          break
        blocks.alloc(seq)
      remaining = seq.num_tokens - seq.num_cached_tokens
      seq.num_scheduled_tokens = min(remaining, budget)
      budget -= seq.num_scheduled_tokens
      batch.append(seq)
      if seq.num_scheduled_tokens == remaining:
        seq.status = SequenceStatus.RUNNING
        self.running.append(self.waiting.popleft())
    if batch:
      return batch, True

    # Decode consumes the previously sampled token and reserves the next.
    while self.running and len(batch) < budget:
      seq = self.running.popleft()
      while not blocks.can_append(seq, 1) and self.running:
        self.preempt(self.running.pop())
      if not blocks.can_append(seq, 1):
        self.preempt(seq)
        break
      seq.num_scheduled_tokens = 1
      blocks.may_append(seq, 1)
      batch.append(seq)
    self.running.extendleft(reversed(batch))
    return batch, False

  def preempt(self, seq):
    # The caller popped the request; its history will be replayed on admission.
    seq.status = SequenceStatus.WAITING
    self.block_manager.dealloc(seq)
    self.waiting.appendleft(seq)

  def postprocess(self, seqs, outputs, is_prefill):
    for seq, output in zip(seqs, outputs, strict=True):
      seq.num_cached_tokens += seq.num_scheduled_tokens
      seq.num_scheduled_tokens = 0
      if not output:
        assert is_prefill and seq.num_cached_tokens < seq.num_tokens
        continue

      # Accepted draft tokens are already in token_ids. Only the last is new.
      seq.append_token(output[-1])
      finished = seq.num_gen_tokens >= seq.max_gen_tokens
      for i, tok in enumerate(output):
        if self.params.model.is_eos(tok):
          start = seq.num_tokens - len(output)
          del seq.token_ids[start + i + 1:]
          finished = True
          break
      if finished:
        seq.status = SequenceStatus.FINISHED
        self.block_manager.dealloc(seq)
        self.running.remove(seq)

    # Decode can reserve pages for the next token or a rejected draft.
    # Release them after finished sequences to preserve the free-list order.
    if not is_prefill:
      size = self.params.cache.block_size
      for seq in seqs:
        last_page_start = (len(seq.block_table) - 1) * size
        if last_page_start >= seq.num_cached_tokens:
          self.block_manager.rollback(
            seq, seq.num_tokens - seq.num_cached_tokens,
          )

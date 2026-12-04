from collections import deque

from ..cache.block_manager import BlockManager
from ..model import constant
from .sequence import Sequence, SequenceStatus

class Scheduler:
  def __init__(
    self, max_num_seqs: int, max_num_batched_tokens: int,
    block_manager: BlockManager,
  ):
    self.max_num_seqs = max_num_seqs
    self.max_num_batched_tokens = max_num_batched_tokens
    self.block_manager = block_manager
    self.waiting: deque[Sequence] = deque()
    self.running: deque[Sequence] = deque()

  def add(self, seq: Sequence):
    self.waiting.append(seq)

  def is_finished(self) -> bool:
    return not (self.waiting or self.running)

  def schedule(self) -> tuple[list[Sequence], bool]:
    batch = []
    budget = self.max_num_batched_tokens
    blocks = self.block_manager
    while self.waiting and budget and len(self.running) < self.max_num_seqs:
      seq = self.waiting[0]
      if seq.gdn_slot == -1:
        if not blocks.can_allocate(seq):
          break
        blocks.allocate(seq)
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
      while not blocks.can_append(seq) and self.running:
        self.preempt(self.running.pop())
      if not blocks.can_append(seq):
        self.preempt(seq)
        break
      seq.num_scheduled_tokens = 1
      seq.is_prefill = False
      blocks.may_append(seq)
      batch.append(seq)
    self.running.extendleft(reversed(batch))
    return batch, False

  def preempt(self, seq: Sequence):
    # The caller popped the request; its history will be replayed on admission.
    seq.status = SequenceStatus.WAITING
    seq.is_prefill = True
    self.block_manager.deallocate(seq)
    self.waiting.appendleft(seq)

  def postprocess(
    self, seqs: list[Sequence], token_ids: list[int | None], is_prefill: bool,
  ):
    for seq, tok in zip(seqs, token_ids):
      seq.num_cached_tokens += seq.num_scheduled_tokens
      seq.num_scheduled_tokens = 0
      if is_prefill and seq.num_cached_tokens < seq.num_tokens:
        continue
      assert tok is not None
      seq.append_token(tok)
      if (
        tok == constant.eos_token_id
        or seq.num_completion_tokens >= seq.max_tokens
      ):
        seq.status = SequenceStatus.FINISHED
        self.block_manager.deallocate(seq)
        self.running.remove(seq)

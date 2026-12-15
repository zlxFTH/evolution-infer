from collections import deque

from .sequence import SequenceStatus

class Scheduler:
  def __init__(self, params, block_manager):
    self.params        = params
    self.block_manager = block_manager
    self.pending_prefill = deque()
    self.pending_decode  = deque()

  def add(self, seq):
    self.pending_prefill.append(seq)

  def _schedule_prefill(self):
    seqs          = []
    budget        = self.params.scheduler.max_batched_tokens
    block_manager = self.block_manager

    while (
      self.pending_prefill and budget
      and len(self.pending_decode) < self.params.scheduler.max_seqs
    ):
      seq = self.pending_prefill[0]

      if not seq.block_table:
        block_manager.alloc(seq)

      remaining = seq.num_tokens - seq.num_cached_tokens
      seq.num_scheduled_tokens = min(remaining, budget)
      budget -= seq.num_scheduled_tokens
      seqs.append(seq)

      if seq.num_scheduled_tokens == remaining:
        seq.status = SequenceStatus.PENDING_DECODE
        self.pending_decode.append(self.pending_prefill.popleft())
    return seqs

  def _schedule_decode(self):
    seqs = list(self.pending_decode)
    for seq in seqs:
      seq.num_scheduled_tokens = 1
      self.block_manager.sync(seq)
    return seqs

  def schedule(self):
    seqs = self._schedule_prefill()
    if seqs:
      return seqs, True
    return self._schedule_decode(), False

  def upd_status(self, seqs):
    done = []
    for seq in seqs:
      if seq.num_gen_tokens == seq.max_gen_tokens:
        seq.status = SequenceStatus.DONE
      if seq.status is SequenceStatus.DONE:
        self.block_manager.dealloc(seq)
        self.pending_decode.remove(seq)
        done.append(seq)
    return done

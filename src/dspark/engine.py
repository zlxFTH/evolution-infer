import torch
from torch import Tensor

from infer.engine.engine import EngineConfig, LLMEngine
from infer.engine.sequence import Sequence, SequenceStatus

from .model import DSparkModel
from .scheduler import ConfidenceScheduler
from .verify import verify_draft

class DSparkEngine(LLMEngine):
  def __init__(
    self, model, drafter: DSparkModel, config: EngineConfig,
    conf_scheduler: ConfidenceScheduler | None = None,
    eos_token_id=None, device="cuda",
  ):
    super().__init__(model, config, eos_token_id, device)
    self.drafter = drafter
    self.conf_scheduler = conf_scheduler or ConfidenceScheduler()
    self.anchor_hiddens: dict[int, tuple[Tensor, ...]] = {}

  def _forward(self, seqs, is_prefill, logits_to_keep):
    positions, ids, ctx = self._pack(seqs, is_prefill)
    logits, hiddens = self.model(
      positions, ids, self.cache, batch_ctx=ctx,
      logits_to_keep=logits_to_keep,
      hidden_layers=self.drafter.cfg.hidden_layers,
    )
    return logits, hiddens, ctx.cu_seqlens_q

  def _save_anchor(self, seq, hiddens, pos):
    # Keep the last cached token's features, not the entire packed buffer.
    self.anchor_hiddens[seq.seq_id] = tuple(h[pos].clone() for h in hiddens)

  def _prefill(self, seqs):
    logits, hiddens, offsets = self._forward(seqs, True, 1)
    tokens = []
    for i, seq in enumerate(seqs):
      end = seq.num_cached_tokens + seq.num_scheduled_tokens
      tok = None
      if end == seq.num_tokens:
        self._save_anchor(seq, hiddens, offsets[i + 1] - 1)
        tok = seq.sampling.sample(logits[i])
      tokens.append(tok)
    self.scheduler.postprocess(seqs, tokens, True)

  def _reserve(self, seqs, drafts, conf_probs):
    max_lens = [seq.max_tokens - seq.num_completion_tokens - 1 for seq in seqs]
    lengths = self.conf_scheduler.schedule(conf_probs, max_lens)
    # The base scheduler already reserved one input per decode request.
    budget = self.scheduler.max_num_batched_tokens - len(seqs)
    blocks = self.block_manager
    for seq, draft, length in zip(seqs, drafts, lengths):
      length = min(length, budget)
      while not blocks.can_append(seq, length):
        length -= 1
      blocks.may_append(seq, length)
      seq.append_tokens(draft[:length])
      seq.num_scheduled_tokens = length + 1
      budget -= length

  def _decode(self, seqs):
    layers = zip(*(self.anchor_hiddens[seq.seq_id] for seq in seqs))
    hiddens = tuple(torch.stack(layer) for layer in layers)
    tokens = torch.tensor(
      [seq.token_ids[-1] for seq in seqs], device=self.device,
    )
    drafts, probs, conf_probs = self.drafter.draft(
      hiddens, tokens, [seq.sampling for seq in seqs], self.model.lm_head,
    )
    self._reserve(seqs, drafts, conf_probs)
    slots = [seq.gdn_slot for seq in seqs if seq.num_scheduled_tokens > 1]
    slot_indices = {slot: i for i, slot in enumerate(slots)}
    snap = self.cache.snapshot_gdn(slots) if slots else None
    logits, hiddens, offsets = self._forward(seqs, False, 0)

    replay, emitted = [], []
    for i, seq in enumerate(seqs):
      start, end = offsets[i:i + 2]
      length = end - start - 1
      output, accepted = verify_draft(
        logits[start:end], drafts[i][:length], seq.sampling, probs[i],
      )
      emitted.append(output)
      seq.num_scheduled_tokens = accepted + 1
      if accepted == length:
        self._save_anchor(seq, hiddens, end - 1)
      else:
        del seq.token_ids[seq.num_cached_tokens + accepted + 1:]
        replay.append(seq)
    # Release verification logits before projecting the replay batch.
    del logits, hiddens
    if replay:
      replay_slots = [seq.gdn_slot for seq in replay]
      indices = [slot_indices[slot] for slot in replay_slots]
      self.cache.restore_gdn(replay_slots, tuple(s[:, indices] for s in snap))
      _, hiddens, offsets = self._forward(replay, False, 1)
      for seq, end in zip(replay, offsets[1:]):
        self._save_anchor(seq, hiddens, end - 1)
    self._commit(seqs, emitted)

  def _commit(self, seqs, emitted):
    final_tokens = []
    for seq, output in zip(seqs, emitted):
      # The accepted prefix is already in token_ids. Stop at the first EOS,
      # which may be in that prefix rather than the correction/bonus token.
      for i, tok in enumerate(output):
        if tok in seq.eos_token_ids:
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
    for seq_id in self.anchor_hiddens.keys() - running:
      del self.anchor_hiddens[seq_id]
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
      del self.anchor_hiddens[seq.seq_id]
    return finished

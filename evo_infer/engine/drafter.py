import torch

from .. import copy_locator
from ..copygen import MIN_COPY
from ..dspark.scheduler import ConfidenceScheduler

def _reserve(seq, extra, budget, block_manager):
  extra = extra[:max(0, budget)]
  while extra and not block_manager.can_append(seq, len(extra)):
    extra.pop()
  if extra:
    block_manager.may_append(seq, len(extra))
    seq.append_tokens(extra)
    seq.num_scheduled_tokens = len(extra) + 1
    budget -= len(extra)
  return extra, budget

class CopyDrafter:
  def __init__(self, model):
    self.model = model
    self.need_final_hidden = getattr(model, "need_final_hidden", False)
    self.states = {}

  @property
  def hidden_layers(self):
    return () if self.need_final_hidden else copy_locator.HIDDEN_LAYERS

  def commit(self, seq, hidden, by_layer, start, end):
    if seq.seq_id not in self.states:
      self.states[seq.seq_id] = self.model.new_session(
        seq.token_ids, seq.max_gen_tokens,
      )
    cached = seq.num_cached_tokens
    ids = seq.token_ids[cached:cached + end - start]
    feat = (
      hidden[end - 1] if self.need_final_hidden
      else tuple(by_layer[i][start:end] for i in self.hidden_layers)
    )
    self.states[seq.seq_id].commit(ids, feat)

  def propose(self, seqs, budget, block_manager):
    extras = {}
    for seq in seqs:
      state = self.states[seq.seq_id]
      last = seq.token_ids[-1]
      remaining = seq.max_gen_tokens - seq.num_gen_tokens
      draft = state.propose(seq.token_ids[:-1], None, last, remaining)
      min_copy = getattr(
        state, "min_copy", getattr(self.model, "min_copy", MIN_COPY),
      )
      if len(draft) >= min_copy and draft[0] == last:
        length = 1 + max(0, min(budget, remaining - 1))
        extra, budget = _reserve(
          seq, list(draft[1:length]), budget, block_manager,
        )
        if extra:
          extras[seq.seq_id] = extra
    return extras, budget

  def prune(self, running):
    for seq_id in self.states.keys() - running:
      del self.states[seq_id]

  def drop(self, seq_id):
    self.states.pop(seq_id, None)

class DSparkDrafter:
  def __init__(self, model, lm_head, device):
    self.model = model
    self.lm_head = lm_head
    self.device = device
    self.conf_scheduler = ConfidenceScheduler()
    self.need_final_hidden = False
    self.anchor_hiddens = {}

  @property
  def hidden_layers(self):
    return self.model.cfg.hidden_layers

  def commit(self, seq, hidden, by_layer, start, end):
    self.anchor_hiddens[seq.seq_id] = tuple(
      by_layer[i][end - 1].clone() for i in self.hidden_layers
    )

  def propose(self, seqs, budget, block_manager):
    layers = zip(*(self.anchor_hiddens[seq.seq_id] for seq in seqs))
    hiddens = tuple(torch.stack(layer) for layer in layers)
    tokens = torch.tensor(
      [seq.token_ids[-1] for seq in seqs], device=self.device,
    )
    drafts, conf_probs = self.model.draft(hiddens, tokens, self.lm_head)
    max_lens = [
      seq.max_gen_tokens - seq.num_gen_tokens - 1 for seq in seqs
    ]
    lengths = self.conf_scheduler.schedule(conf_probs, max_lens)
    extras = {}
    for seq, draft, length in zip(seqs, drafts, lengths):
      extra, budget = _reserve(
        seq, list(draft[:length]), budget, block_manager,
      )
      if extra:
        extras[seq.seq_id] = extra
    return extras, budget

  def prune(self, running):
    for seq_id in self.anchor_hiddens.keys() - running:
      del self.anchor_hiddens[seq_id]

  def drop(self, seq_id):
    self.anchor_hiddens.pop(seq_id, None)

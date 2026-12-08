import torch
import torch.nn.functional as F

from ..copygen.heads import DEFAULT_TRIGGER_THRESHOLD
from ..dspark.scheduler import DEFAULT_VERIFY_COST_RATIO, ConfidenceScheduler
from ..mix import MixSession, propose_mix
from ..ngram import NGram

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

class CopyGenDrafter:
  def __init__(self, heads):
    self.heads = heads
    self.states = {}

  @property
  def hidden_layers(self):
    return ()

  def commit(self, seq, final_hidden):
    sid = seq.seq_id
    cached = seq.num_cached_tokens
    size = len(final_hidden)
    if sid not in self.states:
      prompt = seq.token_ids[:cached + size]
      self.states[sid] = self.heads.new_session(
        prompt, (), DEFAULT_TRIGGER_THRESHOLD,
      )
    ids = seq.token_ids[cached:cached + size]
    self.states[sid].commit(ids, final_hidden[-1])

  def propose(self, seqs, budget, block_manager):
    extras = {}
    for seq in seqs:
      state = self.states[seq.seq_id]
      last = seq.token_ids[-1]
      limit = min(seq.max_gen_tokens - seq.num_gen_tokens, budget + 1)
      draft = state.propose(seq.token_ids[:-1], last, limit)
      if len(draft) >= state.min_copy and draft[0] == last:
        extra, budget = _reserve(
          seq, list(draft[1:]), budget, block_manager,
        )
        if extra:
          extras[seq.seq_id] = extra
    return extras, budget

  def prune(self, running):
    for seq_id in self.states.keys() - running:
      del self.states[seq_id]

  def drop(self, seq_id):
    self.states.pop(seq_id, None)

class CopyLocatorDrafter:
  def __init__(self, l_locator, r_locator):
    self.l_locator = l_locator
    self.r_locator = r_locator
    self.l_states = {}
    self.r_states = {}
    self.min_copy = l_locator.min_copy

  @property
  def hidden_layers(self):
    return tuple(dict.fromkeys((
      *self.l_locator.hidden_layers, *self.r_locator.hidden_layers,
    )))

  def commit(self, seq, by_layer, start, end):
    sid = seq.seq_id
    cached = seq.num_cached_tokens
    size = end - start
    if sid not in self.l_states:
      prompt = seq.token_ids[:cached + size]
      self.l_states[sid] = self.l_locator.new_session(
        prompt, seq.max_gen_tokens, None,
      )
    if sid not in self.r_states:
      prompt = seq.token_ids[:cached + size]
      self.r_states[sid] = self.r_locator.new_session(
        prompt, seq.max_gen_tokens,
      )
    ids = seq.token_ids[cached:cached + size]
    l_feat = tuple(
      by_layer[i][start:end] for i in self.l_locator.hidden_layers
    )
    r_feat = tuple(
      by_layer[i][start:end] for i in self.r_locator.hidden_layers
    )
    self.l_states[sid].commit(ids, l_feat)
    self.r_states[sid].commit(ids, r_feat)

  def propose(self, seqs, budget, block_manager):
    extras = {}
    for seq in seqs:
      sid = seq.seq_id
      max_draft_len = min(
        seq.max_gen_tokens - seq.num_gen_tokens - 1, budget,
      )
      if max_draft_len + 1 < self.min_copy:
        continue
      l_state = self.l_states[sid]
      if l_state.visible < self.min_copy:
        continue
      last = seq.token_ids[-1]
      left = l_state.locate(last)
      if left is None:
        continue
      right = self.r_states[sid].locate(left)
      if right - left < self.min_copy:
        continue
      end = min(right, left + 1 + max_draft_len)
      extra, budget = _reserve(
        seq, seq.token_ids[left + 1:end], budget, block_manager,
      )
      if extra:
        extras[sid] = extra
    return extras, budget

  def prune(self, running):
    for seq_id in self.l_states.keys() - running:
      del self.l_states[seq_id]
    for seq_id in self.r_states.keys() - running:
      del self.r_states[seq_id]

  def drop(self, seq_id):
    self.l_states.pop(seq_id, None)
    self.r_states.pop(seq_id, None)

class NGramDrafter:
  def __init__(self, ngram_size, draft_len):
    self.ngram_size = ngram_size
    self.draft_len = draft_len
    self.states = {}

  @property
  def hidden_layers(self):
    return ()

  def commit(self, seq, start, end):
    sid = seq.seq_id
    cached = seq.num_cached_tokens
    if sid not in self.states:
      self.states[sid] = NGram(self.ngram_size, self.draft_len)
    ids = seq.token_ids[cached:cached + end - start]
    self.states[sid].commit(ids)

  def propose(self, seqs, budget, block_manager):
    extras = {}
    for seq in seqs:
      state = self.states[seq.seq_id]
      max_draft_len = min(
        seq.max_gen_tokens - seq.num_gen_tokens - 1, budget,
      )
      if max_draft_len <= 0:
        continue
      draft = state.propose(seq.token_ids[-1], max_draft_len)
      extra, budget = _reserve(seq, draft, budget, block_manager)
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
    self.conf_scheduler = ConfidenceScheduler(DEFAULT_VERIFY_COST_RATIO, None)
    self.ctx_kvs = {}

  @property
  def hidden_layers(self):
    return self.model.cfg.hidden_layers

  def commit(self, seq, by_layer, start, end):
    cached = seq.num_cached_tokens
    hiddens = tuple(by_layer[i][start:end] for i in self.hidden_layers)
    positions = torch.arange(cached, cached + end - start, device=self.device)
    new_kvs = self.model.encode_context(hiddens, positions)
    if seq.seq_id not in self.ctx_kvs:
      self.ctx_kvs[seq.seq_id] = list(new_kvs)
      return
    cur = self.ctx_kvs[seq.seq_id]
    for i, (k_new, v_new) in enumerate(new_kvs):
      k_old, v_old = cur[i]
      cur[i] = (torch.cat((k_old, k_new), dim=0),
                torch.cat((v_old, v_new), dim=0))

  def propose(self, seqs, budget, block_manager):
    ctx_kvs = [self.ctx_kvs[seq.seq_id] for seq in seqs]
    lens = [kv[0][0].size(0) for kv in ctx_kvs]
    c_max = max(lens)

    def pad_kv(layer, idx):
      return torch.stack([
        F.pad(kv[layer][idx], (0, 0, 0, 0, 0, c_max - kv[layer][idx].size(0)))
        for kv in ctx_kvs
      ])

    padded_kvs = tuple(
      (pad_kv(layer, 0), pad_kv(layer, 1)) for layer in range(len(ctx_kvs[0]))
    )
    ctx_lens = torch.tensor(lens, dtype=torch.long, device=self.device)
    tokens = torch.tensor(
      [seq.token_ids[-1] for seq in seqs], device=self.device,
    )
    drafts, conf_probs = self.model.draft(
      padded_kvs, ctx_lens, tokens, self.lm_head,
    )
    max_lens = [
      max(0, seq.max_gen_tokens - seq.num_gen_tokens - 1) for seq in seqs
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
    for seq_id in self.ctx_kvs.keys() - running:
      del self.ctx_kvs[seq_id]

  def drop(self, seq_id):
    self.ctx_kvs.pop(seq_id, None)

class MixDrafter:
  def __init__(self, model, lm_head, device):
    self.model = model
    self.lm_head = lm_head
    self.device = device
    self.states = {}

  @property
  def hidden_layers(self):
    return self.model.cfg.hidden_layers

  def commit(self, seq, by_layer, start, end):
    sid = seq.seq_id
    cached = seq.num_cached_tokens
    size = end - start
    if sid not in self.states:
      prompt = seq.token_ids[:cached + size]
      self.states[sid] = MixSession(self.model, prompt, seq.max_gen_tokens)
    ids = seq.token_ids[cached:cached + size]
    hiddens = tuple(by_layer[i][start:end] for i in self.hidden_layers)
    self.states[sid].commit(ids, hiddens, cached, self.device)

  def propose(self, seqs, budget, block_manager):
    return propose_mix(
      self.model, self.lm_head, self.states, seqs, budget,
      block_manager, _reserve,
    )

  def prune(self, running):
    for seq_id in self.states.keys() - running:
      del self.states[seq_id]

  def drop(self, seq_id):
    self.states.pop(seq_id, None)

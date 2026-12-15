import torch

from ..copygen import CopyGenHeads, CopyGenSession
from .. import dspark
from ..l_locator import LLocator, LSession, commit_l_batch
from ..mix import Mix, MixSession, propose_mix
from ..ngram import NGram
from ..params import SPEC_MODES
from ..r_locator import RLocator, RSession, commit_r_batch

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

def _pack_selected(selected, spans):
  total  = selected[0].size(0)
  contig = (
    spans[0][0] == 0
    and spans[-1][1] == total
    and all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
  )
  if contig:
    return selected, spans, [end - 1 for _, end in spans]
  packed = tuple(
    torch.cat([h[s:e] for s, e in spans], dim=0) for h in selected
  )
  out_spans, last_idx, off = [], [], 0
  for s, e in spans:
    size = e - s
    out_spans.append((off, off + size))
    last_idx.append(off + size - 1)
    off += size
  return packed, out_spans, last_idx

def _pack_1d(tensor, spans):
  total  = tensor.size(0)
  contig = (
    spans[0][0] == 0
    and spans[-1][1] == total
    and all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
  )
  if contig:
    return tensor
  return torch.cat([tensor[s:e] for s, e in spans], dim=0)

def _pack_pos(seqs, spans, device):
  pos = [
    p for seq, (s, e) in zip(seqs, spans)
    for p in range(seq.num_cached_tokens, seq.num_cached_tokens + e - s)
  ]
  return torch.tensor(pos, dtype=torch.long, device=device)

def _load_module(module, path, device, dtype):
  if path is not None:
    state = torch.load(path, map_location='cpu', weights_only=True)
    module.load_state_dict(state)
  return module.to(device=device, dtype=dtype).eval()

def _load_optional(path):
  if path is None:
    return None
  return torch.load(path, map_location='cpu', weights_only=True)

def _dspark_block_bytes(params):
  d = params.dspark
  return (
    2 * d.num_layers * params.cache.block_size * d.num_kv_heads * d.head_dim
    * params.runtime.dtype.itemsize
  )

def _locator_session_bytes(params):
  capacity = params.scheduler.max_seqs * params.runtime.max_tot_tokens
  # LSession stores K and V, RSession stores X.
  return 3 * capacity * params.spec.locator_dim * params.runtime.dtype.itemsize

class _StateDrafter:
  def init_cache(self, num_blocks):
    pass

  def prune(self, running):
    for seq_id in self.states.keys() - running:
      del self.states[seq_id]

  def drop(self, seq_id):
    self.states.pop(seq_id, None)

class CopyGenDrafter(_StateDrafter):
  need_selected = False
  block_bytes   = 0
  session_bytes = 0

  def __init__(self, heads):
    self.heads    = heads
    self.states   = {}
    self.min_copy = heads.params.spec.min_copy

  def commit(self, seqs, hidden, selected, spans, kv_slots):
    for seq, (start, end) in zip(seqs, spans):
      sid    = seq.seq_id
      cached = seq.num_cached_tokens
      if sid not in self.states:
        prompt = seq.token_ids[:seq.num_prompt_tokens]
        self.states[sid] = CopyGenSession(self.heads, prompt)
      ids = seq.token_ids[cached:cached + end - start]
      self.states[sid].commit(ids, hidden[end - 1])

  def propose(self, seqs, budget, block_manager, temperature):
    extras = {}
    for seq in seqs:
      max_draft_len = min(
        seq.max_gen_tokens - seq.num_gen_tokens - 1, budget,
      )
      if max_draft_len + 1 < self.min_copy:
        continue
      state = self.states[seq.seq_id]
      last  = seq.token_ids[-1]
      draft = state.propose(last, max_draft_len + 1)
      if len(draft) >= self.min_copy and draft[0] == last:
        extra, budget = _reserve(
          seq, list(draft[1:]), budget, block_manager,
        )
        if extra:
          extras[seq.seq_id] = extra
    return extras, {}, budget

class CopyLocatorDrafter(_StateDrafter):
  need_selected = True
  block_bytes   = 0

  def __init__(self, l_locator, r_locator):
    self.l_locator     = l_locator
    self.r_locator     = r_locator
    self.states        = {}
    self.min_copy      = l_locator.params.spec.min_copy
    self.session_bytes = _locator_session_bytes(l_locator.params)

  def commit(self, seqs, hidden, selected, spans, kv_slots):
    if not seqs:
      return
    l_s, r_s, ids_list = [], [], []
    for seq, (start, end) in zip(seqs, spans):
      sid = seq.seq_id
      if sid not in self.states:
        prompt = seq.token_ids[:seq.num_prompt_tokens]
        self.states[sid] = (
          LSession(self.l_locator, prompt, seq.max_gen_tokens),
          RSession(self.r_locator, prompt, seq.max_gen_tokens),
        )
      l_sess, r_sess = self.states[sid]
      l_s.append(l_sess)
      r_s.append(r_sess)
      cached = seq.num_cached_tokens
      ids_list.append(seq.token_ids[cached:cached + end - start])
    packed, out_spans, last_idx = _pack_selected(selected, spans)
    commit_l_batch(
      self.l_locator, l_s, ids_list, packed, out_spans, last_idx,
    )
    commit_r_batch(self.r_locator, r_s, packed, out_spans, last_idx)

  def propose(self, seqs, budget, block_manager, temperature):
    eligible, l_sessions, next_ids = [], [], []
    for seq in seqs:
      max_draft_len = min(
        seq.max_gen_tokens - seq.num_gen_tokens - 1, budget,
      )
      l_sess, _ = self.states[seq.seq_id]
      if max_draft_len + 1 >= self.min_copy and l_sess.t >= self.min_copy:
        eligible.append(seq)
        l_sessions.append(l_sess)
        next_ids.append(seq.token_ids[-1])
    tops   = self.l_locator.locate_batch(l_sessions, next_ids, 1)
    extras = {}
    for seq, top in zip(eligible, tops):
      if not top or budget <= 0:
        continue
      max_draft_len = min(
        seq.max_gen_tokens - seq.num_gen_tokens - 1, budget,
      )
      if max_draft_len + 1 < self.min_copy:
        continue
      l = top[0][0]
      r = self.states[seq.seq_id][1].locate(l)
      if r - l < self.min_copy:
        continue
      end = min(r, l + 1 + max_draft_len)
      extra, budget = _reserve(
        seq, seq.token_ids[l + 1:end], budget, block_manager,
      )
      if extra:
        extras[seq.seq_id] = extra
    return extras, {}, budget

class NGramDrafter(_StateDrafter):
  need_selected = False
  block_bytes   = 0
  session_bytes = 0

  def __init__(self, ngram_size, draft_len):
    self.ngram_size = ngram_size
    self.draft_len  = draft_len
    self.states     = {}

  def commit(self, seqs, hidden, selected, spans, kv_slots):
    for seq, (start, end) in zip(seqs, spans):
      sid    = seq.seq_id
      cached = seq.num_cached_tokens
      if sid not in self.states:
        self.states[sid] = NGram(self.ngram_size, self.draft_len)
      ids = seq.token_ids[cached:cached + end - start]
      self.states[sid].commit(ids)

  def propose(self, seqs, budget, block_manager, temperature):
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
    return extras, {}, budget

class DSparkDrafter(_StateDrafter):
  need_selected = True
  session_bytes = 0

  def __init__(self, model, embed_tokens, lm_head):
    self.model          = model
    self.embed_tokens   = embed_tokens
    self.lm_head        = lm_head
    self.conf_scheduler = dspark.Scheduler(model.params)
    self.cache          = None
    self.block_bytes    = _dspark_block_bytes(model.params)

  def init_cache(self, num_blocks):
    self.cache = dspark.KVCache(num_blocks, self.model)

  def prune(self, running):
    pass

  def drop(self, seq_id):
    pass

  def commit(self, seqs, hidden, selected, spans, kv_slots):
    if not seqs:
      return
    packed, _, _ = _pack_selected(selected, spans)
    slots = _pack_1d(kv_slots, spans)
    pos   = _pack_pos(seqs, spans, slots.device)
    dspark.commit(self.model, self.cache, packed, pos, slots)

  def propose(self, seqs, budget, block_manager, temperature):
    btables  = [seq.block_table for seq in seqs]
    ctx_lens = [seq.num_cached_tokens for seq in seqs]
    last_ids = [seq.token_ids[-1] for seq in seqs]
    drafts, conf_probs, probs = self.model.draft(
      self.cache, btables, ctx_lens, last_ids,
      self.embed_tokens, self.lm_head, temperature,
    )
    max_lens = [
      max(0, seq.max_gen_tokens - seq.num_gen_tokens - 1) for seq in seqs
    ]
    lengths = self.conf_scheduler.schedule(conf_probs, max_lens)
    extras, draft_probs = {}, {}
    for row, (seq, draft, length) in enumerate(zip(seqs, drafts, lengths)):
      extra, budget = _reserve(
        seq, list(draft[:length]), budget, block_manager,
      )
      if extra:
        extras[seq.seq_id] = extra
        if probs is not None:
          draft_probs[seq.seq_id] = probs[row, :len(extra)]
    return extras, draft_probs, budget

class MixDrafter(_StateDrafter):
  need_selected = True

  def __init__(self, model, embed_tokens, lm_head):
    self.model         = model
    self.embed_tokens  = embed_tokens
    self.lm_head       = lm_head
    self.states        = {}
    self.d_cache       = None
    self.block_bytes   = _dspark_block_bytes(model.params)
    self.session_bytes = _locator_session_bytes(model.params)

  def init_cache(self, num_blocks):
    self.d_cache = dspark.KVCache(num_blocks, self.model.draft)

  def commit(self, seqs, hidden, selected, spans, kv_slots):
    if not seqs:
      return
    l_s, r_s, ids_list = [], [], []
    for seq, (start, end) in zip(seqs, spans):
      sid = seq.seq_id
      if sid not in self.states:
        prompt = seq.token_ids[:seq.num_prompt_tokens]
        self.states[sid] = MixSession(
          self.model, prompt, seq.max_gen_tokens, self.d_cache,
        )
      sess   = self.states[sid]
      cached = seq.num_cached_tokens
      l_s.append(sess.l_sess)
      r_s.append(sess.r_sess)
      ids_list.append(seq.token_ids[cached:cached + end - start])
      sess.t = cached + end - start
    packed, out_spans, last_idx = _pack_selected(selected, spans)
    slots = _pack_1d(kv_slots, spans)
    pos   = _pack_pos(seqs, spans, slots.device)
    commit_l_batch(
      self.model.start, l_s, ids_list, packed, out_spans, last_idx,
    )
    commit_r_batch(self.model.end, r_s, packed, out_spans, last_idx)
    dspark.commit(self.model.draft, self.d_cache, packed, pos, slots)

  def propose(self, seqs, budget, block_manager, temperature):
    return propose_mix(
      self.model, self.embed_tokens, self.lm_head, self.states, seqs, budget,
      block_manager, _reserve, temperature,
    )

class ChainDrafter:
  def __init__(self, first, second):
    self.first         = first
    self.second        = second
    self.need_selected = first.need_selected or second.need_selected
    self.block_bytes   = first.block_bytes + second.block_bytes
    self.session_bytes = first.session_bytes + second.session_bytes

  def init_cache(self, num_blocks):
    self.first.init_cache(num_blocks)
    self.second.init_cache(num_blocks)

  def commit(self, seqs, hidden, selected, spans, kv_slots):
    self.first.commit(seqs, hidden, selected, spans, kv_slots)
    self.second.commit(seqs, hidden, selected, spans, kv_slots)

  def propose(self, seqs, budget, block_manager, temperature):
    extras, draft_probs, budget = self.first.propose(
      seqs, budget, block_manager, temperature,
    )
    rest = [seq for seq in seqs if seq.seq_id not in extras]
    if rest and budget > 0:
      more, probs, budget = self.second.propose(
        rest, budget, block_manager, temperature,
      )
      extras.update(more)
      draft_probs.update(probs)
    return extras, draft_probs, budget

  def prune(self, running):
    self.first.prune(running)
    self.second.prune(running)

  def drop(self, seq_id):
    self.first.drop(seq_id)
    self.second.drop(seq_id)

def build_drafter(model, params):
  spec   = params.spec
  mode   = spec.mode
  device = params.runtime.device
  dtype  = params.runtime.dtype
  assert isinstance(mode, str) and mode in SPEC_MODES

  if mode == 'none':
    return None

  if mode == 'mix':
    mix = Mix(params)
    if spec.mix_ckpt is not None:
      mix = _load_module(mix, spec.mix_ckpt, device, dtype)
    else:
      mix.load_components(
        _load_optional(spec.dspark_ckpt),
        _load_optional(spec.l_ckpt),
        _load_optional(spec.r_ckpt),
      )
      mix = mix.to(device=device, dtype=dtype).eval()
    return MixDrafter(mix, model.model.embed_tokens, model.lm_head)

  drafters = []
  for name in mode.split('+'):
    if name == 'copygen':
      heads = _load_module(
        CopyGenHeads(params, dropout=0.0), spec.copygen_ckpt, device, dtype,
      )
      drafters.append(CopyGenDrafter(heads))
    elif name == 'copy_locator':
      l_loc = _load_module(LLocator(params), spec.l_ckpt, device, dtype)
      r_loc = _load_module(RLocator(params), spec.r_ckpt, device, dtype)
      drafters.append(CopyLocatorDrafter(l_loc, r_loc))
    elif name == 'ngram':
      drafters.append(NGramDrafter(spec.ngram_size, spec.ngram_draft))
    elif name == 'dspark':
      ds = _load_module(dspark.Model(params), spec.dspark_ckpt, device, dtype)
      drafters.append(DSparkDrafter(
        ds, model.model.embed_tokens, model.lm_head,
      ))
  return drafters[0] if len(drafters) == 1 else ChainDrafter(*drafters)

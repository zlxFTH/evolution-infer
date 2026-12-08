import torch

from ..cache.cache import BatchContext, PagedCache
from ..cache.block_manager import BlockManager, auto_num_blocks
from ..copygen import CopyGenHeads
from ..copygen.heads import DEFAULT_DROPOUT
from ..dspark import DSparkConfig, DSparkModel, verify_draft
from ..l_locator import (
  COARSE_WINDOW, N_HEADS, RIGHT_WINDOW, TOP_M, build_l_locator,
)
from ..mix import Mix, MixConfig
from ..params import SPEC_MODES
from ..r_locator import (
  DEFAULT_MAX_SCAN, DEFAULT_WINDOW, EARLY_STOP_EPS, MAX_TRAIN_LEN,
  SCAN_CHUNK, TRAIN_WINDOWS, build_r_locator,
)
from .drafter import (
  CopyGenDrafter, CopyLocatorDrafter, DSparkDrafter, MixDrafter, NGramDrafter,
)
from .scheduler import Scheduler
from .sequence import Sequence, SequenceStatus

def _load_state(module, path, device, dtype):
  state = torch.load(path, map_location="cpu", weights_only=True)
  module.load_state_dict(state)
  return module.to(device=device, dtype=dtype).eval()

def _build_r(spec, dim):
  if spec.r_backend == 'two_stage':
    return build_r_locator(
      spec.r_backend, d_model=dim, d=spec.locator_dim, d_span=None,
      min_copy=spec.min_copy,
    )
  if spec.r_backend == 'full_attn':
    return build_r_locator(
      spec.r_backend, d_model=dim, d=spec.locator_dim, min_copy=spec.min_copy,
      window=DEFAULT_WINDOW, train_windows=TRAIN_WINDOWS, n_heads=N_HEADS,
    )
  return build_r_locator(
    spec.r_backend, d_model=dim, d=spec.locator_dim, min_copy=spec.min_copy,
    max_scan=DEFAULT_MAX_SCAN, max_train_len=MAX_TRAIN_LEN,
    scan_chunk=SCAN_CHUNK, early_stop_eps=EARLY_STOP_EPS, n_heads=N_HEADS,
  )

class LLMEngine:
  def __init__(self, model, params):
    self.params = params
    self.model = model
    self.num_kvcache_blocks = auto_num_blocks(self.params)
    self.cache = PagedCache(self.num_kvcache_blocks, self.params)
    self.block_manager = BlockManager(
      self.num_kvcache_blocks, self.params,
    )
    self.scheduler = Scheduler(self.params, self.block_manager)
    spec = self.params.spec
    device = self.params.runtime.device
    dtype = self.params.runtime.dtype
    self.mode = spec.mode
    assert isinstance(self.mode, str) and self.mode in SPEC_MODES
    serial_copy = (
      'copygen', 'copy_locator', 'ngram', 'copygen+dspark',
      'copy_locator+dspark',
    )
    self.copy_mode = (
      self.mode.split('+')[0] if self.mode in serial_copy else None
    )
    self.copy_drafter = None
    if self.copy_mode == 'copygen':
      dim = self.params.model.hidden_size
      heads = CopyGenHeads(dim, DEFAULT_DROPOUT)
      if spec.copygen_ckpt is not None:
        heads = _load_state(heads, spec.copygen_ckpt, device, dtype)
      else:
        heads = heads.to(device=device, dtype=dtype).eval()
      self.copy_drafter = CopyGenDrafter(heads)
    elif self.copy_mode == 'copy_locator':
      dim = self.params.model.hidden_size
      l_locator = build_l_locator(
        spec.l_backend, d_model=dim, d=spec.locator_dim,
        min_copy=spec.min_copy, coarse_window=COARSE_WINDOW,
        right_window=RIGHT_WINDOW, top_m=TOP_M, n_heads=N_HEADS,
      )
      r_locator = _build_r(spec, dim)
      if spec.l_ckpt is not None:
        l_locator = _load_state(l_locator, spec.l_ckpt, device, dtype)
      else:
        l_locator = l_locator.to(device=device, dtype=dtype).eval()
      if spec.r_ckpt is not None:
        r_locator = _load_state(r_locator, spec.r_ckpt, device, dtype)
      else:
        r_locator = r_locator.to(device=device, dtype=dtype).eval()
      self.copy_drafter = CopyLocatorDrafter(l_locator, r_locator)
    elif self.copy_mode == 'ngram':
      self.copy_drafter = NGramDrafter(
        spec.ngram_size, spec.ngram_draft,
      )
    self.dspark_drafter = None
    use_dspark = self.mode in (
      'dspark', 'copygen+dspark', 'copy_locator+dspark',
    )
    if use_dspark:
      cfg = DSparkConfig(
        hidden_size=self.params.model.hidden_size,
        vocab_size=self.params.model.vocab_size,
      )
      drafter = DSparkModel(cfg)
      if spec.dspark_ckpt is not None:
        drafter = _load_state(drafter, spec.dspark_ckpt, device, dtype)
      else:
        drafter = drafter.to(device=device, dtype=dtype).eval()
      self.dspark_drafter = DSparkDrafter(drafter, model.lm_head, device)
    self.mix_drafter = None
    if self.mode == 'mix':
      cfg = MixConfig(
        hidden_size=self.params.model.hidden_size,
        dim=spec.locator_dim,
        vocab_size=self.params.model.vocab_size,
        min_copy=spec.min_copy,
      )
      mix_mod = Mix(cfg)
      if spec.mix_ckpt is not None:
        mix_mod = _load_state(mix_mod, spec.mix_ckpt, device, dtype)
      else:
        mix_mod = mix_mod.to(device=device, dtype=dtype).eval()
      self.mix_drafter = MixDrafter(mix_mod, model.lm_head, device)

  @property
  def has_drafter(self):
    return (
      self.copy_drafter is not None or self.dspark_drafter is not None
      or self.mix_drafter is not None
    )

  def add_request(self, prompt_ids, max_gen_tokens):
    if torch.is_tensor(prompt_ids):
      prompt_ids = prompt_ids.tolist()
    max_gen_tokens = min(
      max_gen_tokens,
      max(0, self.params.runtime.max_tot_tokens - len(prompt_ids)),
    )
    seq = Sequence(prompt_ids, max_gen_tokens, self.params)
    if max_gen_tokens <= 0:
      seq.status = SequenceStatus.FINISHED
      return seq
    assert seq.num_tokens
    assert seq.num_blocks <= self.num_kvcache_blocks
    self.scheduler.add(seq)
    return seq

  def _pack(self, seqs, is_prefill):
    input_ids, positions, kv_slots = [], [], []
    q_offsets, q_lens, kv_lens = [0], [], []
    block_size = self.params.cache.block_size
    for seq in seqs:
      start = seq.num_cached_tokens
      length = seq.num_scheduled_tokens
      end = start + length
      if start == 0:
        self.cache.reset_gdn(seq.gdn_id)
      input_ids.extend(seq.token_ids[start:end])
      positions.extend(range(start, end))
      for pos in range(start, end):
        page, offset = divmod(pos, block_size)
        kv_slots.append(seq.block_table[page] * block_size + offset)
      q_offsets.append(len(input_ids))
      q_lens.append(length)
      kv_lens.append(end)

    def tensor(ids):
      return torch.tensor(
        ids, dtype=torch.long, device=self.params.runtime.device,
      )

    ctx = BatchContext(
      is_prefill, q_offsets, q_lens, kv_lens, tensor(kv_slots),
      [seq.block_table for seq in seqs], [seq.gdn_id for seq in seqs],
    )
    return tensor(positions), tensor(input_ids), ctx

  def _commit_drafters(self, seq, final_hidden, by_layer, start, end):
    if self.copy_mode == 'copygen':
      self.copy_drafter.commit(seq, final_hidden[start:end])
    elif self.copy_mode == 'copy_locator':
      self.copy_drafter.commit(seq, by_layer, start, end)
    elif self.copy_mode == 'ngram':
      self.copy_drafter.commit(seq, start, end)
    if self.dspark_drafter is not None:
      self.dspark_drafter.commit(seq, by_layer, start, end)
    if self.mix_drafter is not None:
      self.mix_drafter.commit(seq, by_layer, start, end)

  def _forward(self, seqs, is_prefill, logits_to_keep):
    layers = []
    if self.copy_mode == 'copy_locator':
      layers.extend(self.copy_drafter.hidden_layers)
    if self.dspark_drafter is not None:
      layers.extend(self.dspark_drafter.hidden_layers)
    if self.mix_drafter is not None:
      layers.extend(self.mix_drafter.hidden_layers)
    layers = tuple(dict.fromkeys(layers))
    need_hidden = self.copy_mode == 'copygen'
    positions, ids, ctx = self._pack(seqs, is_prefill)
    out = self.model(
      positions, ids, self.cache, need_hidden, logits_to_keep, layers, ctx,
    )
    if not layers:
      logits, hidden = out if need_hidden else (out, None)
      selected = ()
    elif need_hidden:
      logits, hidden, selected = out
    else:
      logits, selected = out
      hidden = None
    return logits, hidden, dict(zip(layers, selected)), ctx

  def _prefill(self, seqs):
    logits, hidden, by_layer, ctx = self._forward(seqs, True, 1)
    tokens = []
    for i, seq in enumerate(seqs):
      start, end = ctx.q_offsets[i:i + 2]
      self._commit_drafters(seq, hidden, by_layer, start, end)
      done = ctx.kv_lens[i]
      tokens.append(
        logits[i].argmax().item() if done == seq.num_tokens else None,
      )
    self.scheduler.postprocess(seqs, tokens, True)

  def _decode(self, seqs):
    extras = self._propose(seqs)
    gdn_ids = [seq.gdn_id for seq in seqs if seq.num_scheduled_tokens > 1]
    snap = self.cache.snapshot_gdn(gdn_ids) if gdn_ids else None
    gdn_index = {gdn_id: i for i, gdn_id in enumerate(gdn_ids)}
    logits, hidden, by_layer, ctx = self._forward(
      seqs, False, 0 if self.has_drafter else 1,
    )
    emitted, replay = [], []
    for i, seq in enumerate(seqs):
      start, end = ctx.q_offsets[i:i + 2]
      extra = extras.get(seq.seq_id, ())
      output, accepted = verify_draft(logits[start:end], extra)
      emitted.append(output)
      seq.num_scheduled_tokens = accepted + 1
      if accepted == len(extra):
        self._commit_drafters(
          seq, hidden, by_layer, start, start + accepted + 1,
        )
      else:
        del seq.token_ids[seq.num_cached_tokens + accepted + 1:]
        replay.append(seq)
    # Release verification logits before projecting the replay batch.
    del logits, hidden, by_layer
    if replay:
      replay_ids = [seq.gdn_id for seq in replay]
      indices = [gdn_index[gdn_id] for gdn_id in replay_ids]
      self.cache.restore_gdn(
        replay_ids, tuple(s[:, indices] for s in snap),
      )
      _, hidden, by_layer, ctx = self._forward(replay, False, 1)
      for seq, end in zip(replay, ctx.q_offsets[1:]):
        start = end - seq.num_scheduled_tokens
        self._commit_drafters(seq, hidden, by_layer, start, end)
    self._commit(seqs, emitted)

  def _propose(self, seqs):
    extras = {}
    budget = self.params.scheduler.max_num_batched_tokens - len(seqs)
    if self.mix_drafter is not None:
      extras, _ = self.mix_drafter.propose(seqs, budget, self.block_manager)
      return extras
    if self.copy_drafter is not None:
      found, budget = self.copy_drafter.propose(
        seqs, budget, self.block_manager,
      )
      extras.update(found)
    if self.dspark_drafter is not None:
      rest = [seq for seq in seqs if seq.seq_id not in extras]
      if rest:
        found, budget = self.dspark_drafter.propose(
          rest, budget, self.block_manager,
        )
        extras.update(found)
    return extras

  def _commit(self, seqs, emitted):
    final_tokens = []
    for seq, output in zip(seqs, emitted):
      # The accepted prefix is already in token_ids. Stop at the first EOS,
      # which may be in that prefix rather than the correction/bonus token.
      for i, tok in enumerate(output):
        if tok == self.params.model.eos_token_id:
          del seq.token_ids[seq.num_cached_tokens + 1 + i:]
          break
      final_tokens.append(tok)
    self.scheduler.postprocess(seqs, final_tokens, False)
    for seq in seqs:
      # A rejected suffix can have occupied entirely unused KV pages.
      self.block_manager.rollback(
        seq, seq.num_tokens - seq.num_cached_tokens,
      )

  @torch.inference_mode()
  def step(self):
    seqs, is_prefill = self.scheduler.schedule()
    if self.has_drafter:
      running = {seq.seq_id for seq in self.scheduler.running}
      if self.copy_drafter is not None:
        self.copy_drafter.prune(running)
      if self.dspark_drafter is not None:
        self.dspark_drafter.prune(running)
      if self.mix_drafter is not None:
        self.mix_drafter.prune(running)
    if not seqs:
      assert self.scheduler.is_finished()
      return []
    if is_prefill:
      self._prefill(seqs)
    else:
      self._decode(seqs)
    finished = [seq for seq in seqs if seq.status is SequenceStatus.FINISHED]
    for seq in finished:
      if self.copy_drafter is not None:
        self.copy_drafter.drop(seq.seq_id)
      if self.dspark_drafter is not None:
        self.dspark_drafter.drop(seq.seq_id)
      if self.mix_drafter is not None:
        self.mix_drafter.drop(seq.seq_id)
    return finished

  def generate(self, prompts, max_gen_tokens):
    seqs = [self.add_request(ids, max_gen_tokens) for ids in prompts]
    while any(seq.status is not SequenceStatus.FINISHED for seq in seqs):
      self.step()
    return [seq.gen_token_ids for seq in seqs]

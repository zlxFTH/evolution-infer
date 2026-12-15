from dataclasses import replace

import torch

def max_draft_len(seq, budget):
  return min(seq.max_gen_tokens - seq.num_gen_tokens - 1, budget)

def _is_contig(total, spans):
  return (
    spans[0][0] == 0
    and spans[-1][1] == total
    and all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
  )

def pack_selected(selected_hidden, spans):
  if _is_contig(selected_hidden[0].size(0), spans):
    return selected_hidden, spans, [end - 1 for _, end in spans]
  packed = tuple(
    torch.cat([h[s:e] for s, e in spans], dim=0) for h in selected_hidden
  )
  out_spans, last_idx, off = [], [], 0
  for s, e in spans:
    size = e - s
    out_spans.append((off, off + size))
    last_idx.append(off + size - 1)
    off += size
  return packed, out_spans, last_idx

def pack_1d(tensor, spans):
  if _is_contig(tensor.size(0), spans):
    return tensor
  return torch.cat([tensor[s:e] for s, e in spans], dim=0)

def load_ckpt(path):
  if path is None:
    return None
  return torch.load(path, map_location='cpu', weights_only=True)

def load_module(module, path, device, dtype):
  state = load_ckpt(path)
  if state is not None:
    module.load_state_dict(state)
  module = module.to(device=device, dtype=dtype).eval()
  if hasattr(module, "prepare"):
    module.prepare()
  return module

class Drafter:
  need_selected_hidden = False
  block_bytes   = 0
  session_bytes = 0

  def init_cache(self, num_blocks):
    pass

  def remove(self, seq_id):
    pass

class SessionDrafter(Drafter):
  def __init__(self):
    self.states = {}

  def _prepare(self, seq, span):
    sid    = seq.id
    cached = seq.num_cached_tokens
    if sid not in self.states:
      self.states[sid] = self._make(seq)
    start, end = span
    return self.states[sid], seq.tokens[cached:cached + end - start]

  def remove(self, seq_id):
    self.states.pop(seq_id, None)

class ChainDrafter(Drafter):
  def __init__(self, first, second):
    self.first                = first
    self.second               = second
    self.need_selected_hidden = (
      first.need_selected_hidden or second.need_selected_hidden
    )
    self.block_bytes          = first.block_bytes + second.block_bytes
    self.session_bytes        = first.session_bytes + second.session_bytes

  def init_cache(self, num_blocks):
    self.first.init_cache(num_blocks)
    self.second.init_cache(num_blocks)

  def commit(self, list_seq, final_hidden, selected_hidden, ctx):
    if self.first.need_selected_hidden and self.second.need_selected_hidden:
      orig = ctx.gdn.spans
      selected_hidden, spans, _ = pack_selected(selected_hidden, orig)
      ctx = replace(
        ctx,
        positions=pack_1d(ctx.positions, orig),
        kv_slots=pack_1d(ctx.kv_slots, orig),
        gdn=replace(ctx.gdn, spans=spans),
      )
    self.first.commit(list_seq, final_hidden, selected_hidden, ctx)
    self.second.commit(list_seq, final_hidden, selected_hidden, ctx)

  def propose(self, list_seq, budget, temperature):
    extras, draft_probs = self.first.propose(list_seq, budget, temperature)
    budget -= sum(len(v) for v in extras.values())
    rest    = [seq for seq in list_seq if seq.id not in extras]
    if rest and budget > 0:
      more, probs = self.second.propose(rest, budget, temperature)
      extras.update(more)
      draft_probs.update(probs)
    return extras, draft_probs

  def remove(self, seq_id):
    self.first.remove(seq_id)
    self.second.remove(seq_id)

def _build_one(name, model, params):
  if name == 'copygen':
    from ..copygen.drafter import CopyGenDrafter
    return CopyGenDrafter.build(model, params)
  if name == 'copy_locator':
    from ..copy_locator import CopyLocatorDrafter
    return CopyLocatorDrafter.build(model, params)
  if name == 'ngram':
    from ..ngram.ngram import NGramDrafter
    return NGramDrafter.build(model, params)
  if name == 'dspark':
    from ..dspark.drafter import DSparkDrafter
    return DSparkDrafter.build(model, params)
  from ..mix.drafter import MixDrafter
  return MixDrafter.build(model, params)

def build_drafter(model, params):
  mode = params.spec.mode
  if mode == 'none':
    return None
  drafters = [_build_one(name, model, params) for name in mode.split('+')]
  return drafters[0] if len(drafters) == 1 else ChainDrafter(*drafters)

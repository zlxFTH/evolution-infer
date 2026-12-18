from .. import dspark
from ..dspark import drafter as dspark_drafter
from ..dspark import scheduler as ds_scheduler
from ..l_locator import LSession
from ..r_locator import RSession
from .model import _build_prefix_trie

class MixSession:
  def __init__(self, mix, prompt_ids, max_new_tokens, d_cache):
    self.mix = mix
    self.params = mix.params
    self.l_sess = LSession(mix.start, prompt_ids, max_new_tokens)
    self.r_sess = RSession(mix.end, prompt_ids, max_new_tokens)
    self.d_cache = d_cache

  @property
  def t(self):
    return self.l_sess.t

  def locate(self, next_id):
    return self.l_sess.locate(next_id, self.params.mix.top_r)

def _prepare_trie(mix, seq, sess, top, max_len):
  s, ds = mix.params.spec, mix.params.dspark
  top = [(pos, sc) for pos, sc in top if sess.t - pos >= s.min_copy]
  if not top:
    return None

  w = min(ds.mix_size, max_len)
  branches, starts, can_extend = [], [], []
  for pos, _ in top:
    end = min(sess.t, pos + 1 + w)
    b = seq.tokens[pos + 1 : end]
    branches.append(b)
    starts.append(pos)
    can_extend.append(len(b) == w and end < sess.t and w < max_len)

  trie = _build_prefix_trie(seq.tokens[-1], branches, starts, can_extend)
  return trie if len(trie[0]) > 1 else None

def _finish_trie(mix, seq, sess, trie, edge_p, max_len):
  mx = mix.params.mix
  _, _, depths, children, min_rank, best_l, ext_l = trie
  u, stopped_early = 0, False
  while children[u]:
    valid = [
      v for v in children[u].values() if edge_p[v - 1] >= mx.uncertain
    ]
    if not valid:
      stopped_early = True
      break
    u = min(valid, key=lambda v: min_rank[v])

  if not stopped_early and ext_l[u] is not None:
    l_star = ext_l[u]
    r = sess.r_sess.locate(l_star, max_len)
    extra = seq.tokens[l_star + 1 : r]
  elif u > 0:
    l_star = best_l[u]
    extra = seq.tokens[l_star + 1 : l_star + 1 + depths[u]]
  else:
    extra = []

  return list(extra) if len(extra) >= 3 else None

def propose_mix(
  mix, embed_tokens, lm_head, sessions, list_seq, budget, temperature,
  draft_graph=None, scheduler=None,
):
  s, mx = mix.params.spec, mix.params.mix
  extras, draft_probs = {}, {}

  eligible, l_sessions, next_ids = [], [], []
  for seq in list_seq:
    max_len = min(seq.max_gen_tokens - seq.num_gen_tokens - 1, budget)
    sess = sessions[seq.id]
    if max_len > 0 and max_len + 1 >= s.min_copy and sess.t >= s.min_copy:
      eligible.append(seq.id)
      l_sessions.append(sess.l_sess)
      next_ids.append(seq.tokens[-1])
  tops = dict(zip(
    eligible, mix.start.locate_batch(l_sessions, next_ids, mx.top_r),
  ))

  tries = {}
  b_tables, b_ctx, b_tok, b_par, b_dep, b_ids = [], [], [], [], [], []
  for seq in list_seq:
    max_len = min(seq.max_gen_tokens - seq.num_gen_tokens - 1, budget)
    if max_len <= 0:
      continue
    sess = sessions[seq.id]
    top = tops.get(seq.id, []) if max_len + 1 >= s.min_copy else []
    if not top:
      continue
    trie = _prepare_trie(mix, seq, sess, top, max_len)
    if trie is None:
      continue
    tries[seq.id] = trie
    b_ids.append(seq.id)
    b_tables.append(seq.block_table)
    b_ctx.append(sess.t)
    b_tok.append(trie[0])
    b_par.append(trie[1])
    b_dep.append(trie[2])

  scored = {}
  if b_ids:
    d_cache = sessions[b_ids[0]].d_cache
    edge_list = mix.draft.score_trie_batch(
      d_cache, b_tables, b_ctx, b_tok, b_par, b_dep, embed_tokens, lm_head,
    )
    scored = dict(zip(b_ids, edge_list))

  need_draft = []
  for seq in list_seq:
    max_len = min(seq.max_gen_tokens - seq.num_gen_tokens - 1, budget)
    if max_len <= 0:
      continue
    trie = tries.get(seq.id)
    if trie is not None:
      copy_draft = _finish_trie(
        mix, seq, sessions[seq.id], trie, scored[seq.id], max_len,
      )
      if copy_draft:
        extra = copy_draft[: budget]
        if extra:
          extras[seq.id] = extra
          budget -= len(extra)
        continue
    need_draft.append(seq)

  if not need_draft or budget <= 0:
    return extras, draft_probs
  d_cache = sessions[need_draft[0].id].d_cache
  ctx_lens = [sessions[seq.id].t for seq in need_draft]
  sched = scheduler or ds_scheduler.Scheduler(mix.params)
  used = sum(len(v) for v in extras.values())
  more, more_probs = dspark_drafter.draft_and_schedule(
    mix.draft, d_cache, draft_graph, sched, embed_tokens, lm_head,
    need_draft, ctx_lens, budget, temperature,
    already_eager=bool(extras), used_draft=used,
  )
  extras.update(more)
  draft_probs.update(more_probs)
  return extras, draft_probs

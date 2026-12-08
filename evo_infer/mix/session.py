import torch
import torch.nn.functional as F

from ..common.index import StartIndex

def _future_lcp(tokens, pos_a, pos_b, max_len):
  k = 0
  while k < max_len and tokens[pos_a + 1 + k] == tokens[pos_b + 1 + k]:
    k += 1
  return k

def _build_agree(tokens, top, probs, best_i, max_extra, device):
  if max_extra <= 0:
    return torch.empty(0, device=device, dtype=torch.float32)
  l_star = top[best_i][0]
  agree = torch.zeros(max_extra, device=device, dtype=torch.float32)
  for (pos, _), prob in zip(top, probs.tolist()):
    lcp = max_extra if pos == l_star else _future_lcp(
      tokens, pos, l_star, max_extra,
    )
    if lcp > 0:
      agree[:lcp] += prob
  return agree

class MixSession:
  def __init__(self, mix, prompt_ids, max_new_tokens):
    self.mix = mix
    self.params = mix.params
    self.prompt_len = len(prompt_ids)
    self.visible = 0
    capacity = self.prompt_len + max_new_tokens
    d = self.params.dspark.draft_dim
    start = mix.start
    w = start.out_norm.weight
    self.start_x = w.new_empty((capacity, d))
    shape = (capacity, start.n_heads, d // start.n_heads)
    self.q_rot = self.start_x.new_empty(shape)
    self.k_rot = self.start_x.new_empty(shape)
    self.v = self.start_x.new_empty(shape)
    self.start_q = None
    self.end_x = mix.end.out_norm.weight.new_empty((capacity, d))
    self.end_q = None
    self.ctx_kv = None
    ids = prompt_ids.tolist() if torch.is_tensor(prompt_ids) else prompt_ids
    self.index = StartIndex(ids, self.params.spec.min_copy)

  @torch.no_grad()
  def commit(self, ids, hiddens, cached, device):
    if not len(ids):
      return
    start_pos = cached
    end_pos = start_pos + len(ids)
    sx = self.mix.start(hiddens)
    sq = self.mix.start.encode_query([h[-1:] for h in hiddens])
    q_rot, k_rot, v = self.mix.start.project_qkv(sx, start_pos)
    self.start_x[start_pos:end_pos] = sx
    self.q_rot[start_pos:end_pos] = q_rot
    self.k_rot[start_pos:end_pos] = k_rot
    self.v[start_pos:end_pos] = v
    self.start_q = sq[-1:]
    self.end_x[start_pos:end_pos] = self.mix.end(hiddens)
    self.end_q = self.mix.end.encode_query([h[-1:] for h in hiddens])[-1:]
    positions = torch.arange(start_pos, end_pos, device=device)
    new_kvs = self.mix.draft.encode_context(hiddens, positions)
    if self.ctx_kv is None:
      self.ctx_kv = list(new_kvs)
    else:
      for i, (k_new, v_new) in enumerate(new_kvs):
        k_old, v_old = self.ctx_kv[i]
        self.ctx_kv[i] = (
          torch.cat((k_old, k_new), dim=0),
          torch.cat((v_old, v_new), dim=0),
        )
    n_prompt = max(0, min(len(ids), self.prompt_len - self.visible))
    generated = ids[n_prompt:]
    if torch.is_tensor(generated):
      generated = generated.tolist()
    self.index.extend(generated)
    self.visible = end_pos

  def locate_topk(self, candidates):
    v = self.visible
    qkv = (self.q_rot[:v], self.k_rot[:v], self.v[:v])
    mx = self.params.mix
    return self.mix.start.locate_topk(
      self.start_x[:v], candidates, qkv=qkv, q=self.start_q,
      top_r=mx.top_r, threshold=mx.start_threshold,
    )

  def locate_utility(self, left, p_copy, agree, max_draft_len):
    return self.mix.end.locate_utility(
      self.end_x[:self.visible], left, q=self.end_q, p_copy=p_copy,
      agree=agree, params=self.params, max_draft_len=max_draft_len,
    )

def _pad_ctx_kvs(sessions, seqs):
  kvs = [sessions[seq.seq_id].ctx_kv for seq in seqs]
  lens = [kv[0][0].size(0) for kv in kvs]
  c_max = max(lens)

  def pad_kv(layer, idx):
    return torch.stack([
      F.pad(kv[layer][idx], (0, 0, 0, 0, 0, c_max - kv[layer][idx].size(0)))
      for kv in kvs
    ])

  padded = tuple(
    (pad_kv(layer, 0), pad_kv(layer, 1)) for layer in range(len(kvs[0]))
  )
  device = padded[0][0].device
  ctx_lens = torch.tensor(lens, dtype=torch.long, device=device)
  anchors = torch.tensor([seq.token_ids[-1] for seq in seqs], device=device)
  return padded, ctx_lens, anchors

def _pick_multi_branch(
  mix, state, row, seq, sess, cands, max_len, device, temperature,
):
  s, ds, mx = mix.params.spec, mix.params.dspark, mix.params.mix
  prefix = state.trusted_prefix(row, mx.trusted_survival)
  if prefix:
    matched = [
      c for c in cands
      if seq.token_ids[c[0] + 1 : c[0] + 1 + len(prefix)] == prefix
    ]
    if matched:
      cands = matched
  p_copy, top = sess.locate_topk(cands)
  ds_tokens, ds_util = state.best_draft(
    row, max_len, mx.verify_cost_ratio, mx.replay_cost,
  )
  if not top:
    return ds_tokens, False
  if len(top) == 1:
    l_star, agree = top[0][0], None
  else:
    steps = min(
      ds.block_size, min(sess.visible - pos - 1 for pos, _ in top),
    )
    fine_logits = torch.tensor(
      [sc for _, sc in top], device=device, dtype=torch.float32,
    )
    if steps >= 1:
      cand_toks = torch.tensor(
        [seq.token_ids[pos + 1 : pos + 1 + steps] for pos, _ in top],
        device=device, dtype=torch.long,
      )
      scores = mix.draft.score_candidates(state, row, cand_toks, temperature)
      probs = (fine_logits + scores).softmax(dim=0)
    else:
      probs = fine_logits.softmax(dim=0)
    best_i = int(probs.argmax().item())
    l_star = top[best_i][0]
    max_extra = min(sess.visible - l_star - 1, mx.max_scan - 1, max_len)
    agree = _build_agree(
      seq.token_ids, top, probs, best_i, max_extra, device,
    )
  copy_d, copy_util = sess.locate_utility(l_star, p_copy, agree, max_len)
  if copy_d >= s.min_copy - 1 and copy_util >= ds_util:
    return list(seq.token_ids[l_star + 1 : l_star + 1 + copy_d]), True
  return ds_tokens, False

def propose_mix(
  mix, embed_tokens, lm_head, sessions, seqs, budget, block_manager, reserve,
  temperature,
):
  s, mx = mix.params.spec, mix.params.mix
  extras, draft_probs = {}, {}
  need_draft = []
  cand_map = {}
  for seq in seqs:
    max_len = min(seq.max_gen_tokens - seq.num_gen_tokens - 1, budget)
    if max_len <= 0:
      continue
    sess = sessions[seq.seq_id]
    cands = (
      sess.index.candidates(seq.token_ids[-1])
      if max_len + 1 >= s.min_copy and sess.visible >= s.min_copy
      else []
    )
    if len(cands) == 1:
      p_copy, top = sess.locate_topk(cands)
      if top:
        left = top[0][0]
        d, _ = sess.locate_utility(left, p_copy, None, max_len)
        if d >= s.min_copy - 1:
          extra, budget = reserve(
            seq, list(seq.token_ids[left + 1 : left + 1 + d]),
            budget, block_manager,
          )
          if extra:
            extras[seq.seq_id] = extra
          continue
      cands = []
    cand_map[seq.seq_id] = cands
    need_draft.append(seq)
  if not need_draft or budget <= 0:
    return extras, draft_probs, budget
  padded, ctx_lens, anchors = _pad_ctx_kvs(sessions, need_draft)
  state = mix.draft.forward_draft(
    padded, ctx_lens, anchors, embed_tokens, lm_head, temperature,
  )
  device = anchors.device
  for row, seq in enumerate(need_draft):
    max_len = min(seq.max_gen_tokens - seq.num_gen_tokens - 1, budget)
    if max_len <= 0:
      break
    cands = cand_map[seq.seq_id]
    if len(cands) >= 2:
      draft, is_copy = _pick_multi_branch(
        mix, state, row, seq, sessions[seq.seq_id], cands, max_len, device,
        temperature,
      )
    else:
      draft, _ = state.best_draft(
        row, max_len, mx.verify_cost_ratio, mx.replay_cost,
      )
      is_copy = False
    extra, budget = reserve(seq, draft, budget, block_manager)
    if extra:
      extras[seq.seq_id] = extra
      if not is_copy and state.probs is not None:
        draft_probs[seq.seq_id] = state.probs[row, :len(extra)]
  return extras, draft_probs, budget

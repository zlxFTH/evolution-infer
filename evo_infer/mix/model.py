from collections import deque
import math

import torch
import torch.nn.functional as F
from torch import nn

from .. import dspark
from ..l_locator import LLocator
from ..r_locator import RLocator

MixStart = LLocator

def _build_prefix_trie(last_tok, branches, max_nodes):
  # Build a BFS prefix trie capped at max_nodes so every branch is expanded
  # evenly across depths without exceeding the known-prefix window.
  tokens   = [last_tok]
  parents  = [-1]
  depths   = [0]
  children = [{}]
  paths    = [[] for _ in branches]
  queue    = deque((i, 0, 0) for i in range(len(branches)) if branches[i])
  while queue:
    b_idx, depth, node = queue.popleft()
    tok = branches[b_idx][depth]
    nxt = children[node].get(tok)
    if nxt is None:
      if len(tokens) >= max_nodes:
        continue
      nxt = len(tokens)
      children[node][tok] = nxt
      tokens.append(tok)
      parents.append(node)
      depths.append(depth + 1)
      children.append({})
    paths[b_idx].append(nxt)
    if depth + 1 < len(branches[b_idx]):
      queue.append((b_idx, depth + 1, nxt))
  return tokens, parents, depths, paths

def _trie_anc_mask(parents, device):
  n = len(parents)
  anc = torch.zeros((n, n), dtype=torch.bool, device=device)
  for i, p in enumerate(parents):
    if p >= 0:
      anc[i] = anc[p]
    anc[i, i] = True
  return anc

class VerifyHead(nn.Module):
  def __init__(self, params):
    super().__init__()
    m, d     = params.model, params.dspark
    dim, hid = m.hidden_size, d.head_hidden

    self.h_proj = nn.Linear(dim, hid, bias=False)
    self.e_proj = nn.Linear(dim, hid, bias=False)
    self.net    = nn.Sequential(
      nn.Linear(hid * 2 + 1, hid),
      nn.GELU(),
      nn.Linear(hid, 1),
    )

  def forward(self, h, tok_emb, dot_logit):
    feat = torch.cat(
      (self.h_proj(h), self.e_proj(tok_emb), dot_logit.to(h.dtype)),
      dim=-1,
    )
    return self.net(feat).squeeze(-1).float()

class MixDraft(dspark.Model):
  def __init__(self, params):
    super().__init__(params)
    self.verify_head = VerifyHead(params)

  def verify_logits(self, h, cand_tokens, embed_tokens, lm_head):
    dot = (h.float() * lm_head.weight[cand_tokens].float()).sum(
      dim=-1, keepdim=True,
    )
    return self.verify_head(h, embed_tokens(cand_tokens), dot)

  @torch.inference_mode()
  def verify_prefix(
    self, cache, block_table, ctx_len, prefix_tokens, embed_tokens, lm_head,
  ):
    inputs, targets = prefix_tokens[:-1], prefix_tokens[1:]
    num_steps       = inputs.numel()
    assert num_steps >= 1

    dev  = inputs.device
    pos  = torch.arange(ctx_len, ctx_len + num_steps, device=dev)
    pctx = dspark.build_paged_ctx([block_table], [ctx_len], [num_steps], dev)
    h    = self(embed_tokens(inputs), pos, cache, pctx, "causal")

    return self.verify_logits(h, targets, embed_tokens, lm_head).sigmoid()

  @torch.inference_mode()
  def evaluate_branches(
    self, cache, block_table, ctx_len, last_tok, branches,
    embed_tokens, lm_head,
  ):
    max_nodes = self.params.dspark.mix_size
    dev       = cache.k[0].device
    trimmed   = [b[:max_nodes] for b in branches]
    tokens, parents, depths, paths = _build_prefix_trie(
      last_tok, trimmed, max_nodes + 1,
    )
    if len(tokens) <= 1:
      return (
        torch.zeros(len(branches), device=dev, dtype=torch.float32),
        [torch.empty(0, device=dev, dtype=torch.float32) for _ in branches],
      )
    tok_t = torch.tensor(tokens, dtype=torch.long, device=dev)
    pos_t = torch.tensor(depths, dtype=torch.long, device=dev) + ctx_len
    anc   = _trie_anc_mask(parents, dev)
    pctx  = dspark.build_paged_ctx([block_table], [ctx_len], [len(tokens)], dev)
    h     = self(embed_tokens(tok_t), pos_t, cache, pctx, anc)
    parent_idx = torch.tensor(parents[1:], dtype=torch.long, device=dev)
    v_logits   = self.verify_logits(
      h[parent_idx], tok_t[1:], embed_tokens, lm_head,
    )
    log_p    = F.logsigmoid(v_logits)
    probs    = v_logits.sigmoid()
    common_d = min((len(p) for p in paths if p), default=0)
    scores   = torch.full(
      (len(branches),), -math.inf, device=dev, dtype=torch.float32,
    )
    b_probs  = []
    for i, path in enumerate(paths):
      if not path:
        b_probs.append(torch.empty(0, device=dev, dtype=torch.float32))
        continue
      e_idx = torch.tensor([n - 1 for n in path], dtype=torch.long, device=dev)
      b_probs.append(probs[e_idx])
      scores[i] = log_p[e_idx[:common_d]].sum() if common_d > 0 else 0.0
    return scores, b_probs

def chunk_survival(scores, start, min_copy):
  skip = max(0, min_copy - start)
  if skip >= scores.numel():
    return 0.0
  return F.logsigmoid(-scores[skip :].float()).sum().item()

class MixEnd(RLocator):
  @torch.inference_mode()
  def locate_utility(
    self, x, l, q, p_copy, agree, verify_probs, max_draft_len,
  ):
    s, mx    = self.params.spec, self.params.mix
    t        = len(x)
    span_cap = min(t - l, max_draft_len + 1)
    if span_cap < s.min_copy:
      return 0, -math.inf

    v_surv = (
      None if verify_probs is None or not verify_probs.numel()
      else verify_probs.to(device=x.device, dtype=torch.float32).cumprod(0)
    )
    if v_surv is not None:
      if (
        mx.early_stop_eps > 0
        and float(v_surv[-1].item()) < mx.early_stop_eps
      ):
        span_cap = min(span_cap, v_surv.numel() + 1)
        if span_cap < s.min_copy:
          return 0, -math.inf
      if span_cap - 1 <= v_surv.numel():
        num_extra = span_cap - 1
        base_surv = v_surv[: num_extra]
      else:
        base_surv = self._scan_with_prefix(x, l, q, span_cap, agree, v_surv)
        num_extra = base_surv.numel()
    else:
      base_surv = self._scan_only(x, l, q, span_cap, p_copy, agree)
      num_extra = base_surv.numel()

    if num_extra < s.min_copy - 1:
      return 0, -math.inf
    ag = (
      torch.ones(num_extra, device=x.device, dtype=torch.float32)
      if agree is None
      else agree[: num_extra].to(device=x.device, dtype=torch.float32)
    )
    tok_surv    = base_surv * ag
    d_idx       = torch.arange(1, num_extra + 1, device=x.device)
    branch_ok   = (ag >= mx.branch_threshold).cumprod(0).bool()
    valid       = (d_idx >= s.min_copy - 1) & branch_ok
    exp_emitted = 1.0 + tok_surv.cumsum(0)
    b           = self.params.scheduler.max_seqs
    cost        = (
      1.0 + b * s.verify_cost * d_idx.float()
      + b * s.undo_cost * (1.0 - tok_surv)
    )
    utility   = (exp_emitted / cost).masked_fill(~valid, -math.inf)
    best_idx  = int(utility.argmax().item())
    best_util = float(utility[best_idx].item())
    if not math.isfinite(best_util):
      return 0, -math.inf
    return best_idx + 1, best_util

  def _scan_only(self, x, l, q, span_cap, p_copy, agree):
    s, mx = self.params.spec, self.params.mix
    src   = x[l : l + span_cap]
    _, conv, recur = self.gdn.forward_seq(q, None, None)
    logits, log_surv, start = [], 0.0, 0
    while start < len(src):
      end = min(start + mx.scan_chunk, len(src))
      feat, conv, recur = self.gdn.forward_seq(src[start : end], conv, recur)
      scores = self._score(feat, q)
      logits.append(scores)
      log_surv += chunk_survival(scores, start, s.min_copy)
      start   = end
      scanned = start - 1
      if start > s.min_copy and scanned > 0:
        tail = 1.0 if agree is None else float(agree[scanned - 1])
        if tail < mx.branch_threshold:
          break
        if (
          mx.early_stop_eps > 0
          and p_copy * math.exp(log_surv) * tail < mx.early_stop_eps
        ):
          break
    num_extra = start - 1
    if num_extra < s.min_copy - 1:
      return x.new_empty(0, dtype=torch.float32)
    all_logits = torch.cat(logits, dim=0).float()
    offs       = torch.arange(all_logits.numel(), device=x.device)
    cont       = F.logsigmoid(-all_logits).masked_fill(offs < s.min_copy, 0.0)
    return p_copy * cont.cumsum(0)[1 : num_extra + 1].exp()

  def _scan_with_prefix(self, x, l, q, span_cap, agree, v_surv):
    s, mx = self.params.spec, self.params.mix
    w     = v_surv.numel()
    v_end = float(v_surv[-1].item())
    src   = x[l : l + span_cap]
    _, conv, recur = self.gdn.forward_seq(q, None, None)
    logits, tail_log, start = [], 0.0, 0
    while start < len(src):
      end = min(start + mx.scan_chunk, len(src))
      feat, conv, recur = self.gdn.forward_seq(src[start : end], conv, recur)
      scores = self._score(feat, q)
      logits.append(scores)
      tail_log += chunk_survival(scores, start, max(s.min_copy, w + 1))
      start   = end
      scanned = start - 1
      if scanned > w:
        tail = 1.0 if agree is None else float(agree[scanned - 1])
        if tail < mx.branch_threshold:
          break
        if (
          mx.early_stop_eps > 0
          and v_end * math.exp(tail_log) * tail < mx.early_stop_eps
        ):
          break
    num_extra = start - 1
    if num_extra <= w:
      return v_surv[: num_extra]
    all_logits = torch.cat(logits, dim=0).float()
    offs       = torch.arange(all_logits.numel(), device=x.device)
    cont       = F.logsigmoid(-all_logits).masked_fill(offs < s.min_copy, 0.0)
    tail_surv  = v_surv[-1] * cont[w + 1 : num_extra + 1].cumsum(0).exp()
    return torch.cat((v_surv, tail_surv), dim=0)

class Mix(nn.Module):
  def __init__(self, params):
    super().__init__()
    self.params = params
    self.draft  = MixDraft(self.params)
    self.start  = MixStart(self.params)
    self.end    = MixEnd(self.params)

  def load_components(self, dspark, start, end):
    pairs = ((self.draft, dspark), (self.start, start), (self.end, end))
    for mod, src in pairs:
      if src is not None:
        state = src.state_dict() if isinstance(src, nn.Module) else src
        mod.load_state_dict(state)
    return self

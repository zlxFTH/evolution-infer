from bisect import bisect_right
from collections import defaultdict, deque

import torch
from torch import nn
import torch.nn.functional as F

from infer.model.norm import RMSNorm

HIDDEN_LAYERS = (3, 19, 47, 63)
BLOCK_SIZE = 32
MIN_COPY = 5

class GatedMLP(nn.Module):
  def __init__(self, in_dim, hidden_dim, out_dim=1):
    super().__init__()
    self.norm = RMSNorm(in_dim)
    self.gate = nn.Linear(in_dim, hidden_dim, bias=False)
    self.up = nn.Linear(in_dim, hidden_dim, bias=False)
    self.down = nn.Linear(hidden_dim, out_dim, bias=False)

  def forward(self, x):
    z = self.norm(x)
    return self.down(F.silu(self.gate(z)) * self.up(z))

class FeatureEncoder(nn.Module):
  def __init__(self, d_model=5120, d=512):
    super().__init__()
    self.proj_norms = nn.ModuleList(RMSNorm(d_model) for _ in HIDDEN_LAYERS)
    self.projs = nn.ModuleList(
      nn.Linear(d_model, d, bias=False) for _ in HIDDEN_LAYERS
    )
    self.seg_emb = nn.Embedding(3, d)
    self.out_norm = RMSNorm(d)

  def encode_step(self, hidden, seg_ids):
    x = sum(
      proj(norm(h.to(proj.weight.dtype)))
      for proj, norm, h in zip(self.projs, self.proj_norms, hidden)
    )
    return self.out_norm(x + self.seg_emb(seg_ids))

  def forward(self, hidden, seg_ids):
    return self.encode_step(hidden, seg_ids)

class StageTracker:
  def __init__(self, cot_end_ids=()):
    self.end = (cot_end_ids,) if isinstance(cot_end_ids, int) else (
      tuple(cot_end_ids)
    )
    self.tail = deque(maxlen=len(self.end))
    self.stage = 1 if self.end else 2

  def segments(self, ids, *, prompt=False):
    if prompt:
      return [0] * len(ids)
    segments = []
    for token in ids:
      segments.append(self.stage)
      if self.stage == 1:
        self.tail.append(token)
        if tuple(self.tail) == self.end:
          self.stage = 2
    return segments

def summarize_blocks(h):
  pad = (-len(h)) % BLOCK_SIZE
  shape = (-1, BLOCK_SIZE, h.shape[-1])
  sums = F.pad(h, (0, 0, 0, pad)).reshape(shape).sum(1)
  maxes = F.pad(h, (0, 0, 0, pad), value=-torch.inf).reshape(shape).amax(1)
  return sums, maxes

def _prompt_overlaps(ids):
  # Z values on the reversed prompt give the initial left overlaps in O(T).
  rev = list(reversed(ids))
  z = [0] * len(rev)
  lo = hi = 0
  for i in range(1, len(rev)):
    size = min(hi - i, z[i - lo]) if i < hi else 0
    while i + size < len(rev) and rev[size] == rev[i + size]:
      size += 1
    if i + size > hi:
      lo, hi = i, i + size
    z[i] = size
  return {len(rev) - i: size for i, size in enumerate(z) if size}

class StartIndex:
  def __init__(self, prompt_ids, min_copy=MIN_COPY):
    self.min_copy = min_copy
    self.positions = defaultdict(list)
    for pos, token in enumerate(prompt_ids):
      self.positions[token].append(pos)
    self.visible = len(prompt_ids)
    self.suffixes = _prompt_overlaps(prompt_ids)

  def extend(self, tokens):
    for token in tokens:
      positions = self.positions[token]
      previous = self.suffixes
      self.suffixes = {pos + 1: 1 + previous.get(pos, 0) for pos in positions}
      positions.append(self.visible)
      self.visible += 1

  def dense(self):
    return [
      (pos, self.suffixes.get(pos, 0))
      for pos in range(self.visible - self.min_copy + 1)
    ]

  def candidates(self, next_id):
    positions = self.positions.get(next_id, ())
    count = bisect_right(positions, self.visible - self.min_copy)
    return [(pos, self.suffixes.get(pos, 0)) for pos in positions[:count]]

def feature_prefix(x):
  dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
  return F.pad(x.cumsum(0, dtype=dtype), (0, 0, 1, 0))

def window_means(prefix, starts, stops, window):
  ends = (starts + window).minimum(stops)
  return (prefix[ends] - prefix[starts]) / (ends - starts)[..., None]

def right_window_mean(x, window):
  """Mean of x[i : i + window], clipped to the available prefix."""
  starts = torch.arange(len(x), device=x.device)
  stops = torch.full_like(starts, len(x))
  return window_means(feature_prefix(x), starts, stops, window).to(x.dtype)

def score_stats(scores, valid):
  best = scores.masked_fill(~valid, -torch.inf).amax(1)
  best = best.masked_fill(~valid.any(1), 0)
  average = scores.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)
  return best, average

def start_with_no_copy(head, q, scores, valid):
  best, mean = score_stats(scores, valid)
  stats = torch.stack((best, mean), dim=1)
  no_copy = head(torch.cat((q, stats), dim=1))
  return torch.cat((no_copy, scores.masked_fill(~valid, -torch.inf)), dim=1)

def choose_class(logits, threshold):
  prob, choice = logits.softmax(0).max(0)
  return choice.masked_fill(prob < threshold, 0).item()

class CandidateStart:
  start_threshold = 0.

  def choose_start(self, logits, overlaps, *, min_start_prob=None):
    if min_start_prob is None:
      min_start_prob = self.start_threshold
    return choose_class(logits, min_start_prob)

  def start_logits(self, x, visible, positions, overlaps, *, q=None):
    q = x[visible - 1] if q is None else q
    valid = (positions >= 0) & (positions <= visible[:, None] - self.min_copy)
    values = x[positions.clamp_min(0).minimum(visible[:, None] - 1)]
    suffix = overlaps.to(x.dtype).log1p()[..., None]
    inputs = torch.cat((q[:, None].expand_as(values), values, suffix), dim=-1)
    scores = self.mlp_start(inputs).squeeze(-1)
    return start_with_no_copy(self.mlp_no_copy, q, scores, valid)

  @torch.no_grad()
  def locate(
    self, x, candidates, h=None, summaries=None, *, start_kwargs=None, q=None,
    **thresholds,
  ):
    if not candidates:
      return None
    visible = x.new_tensor([len(x)], dtype=torch.long)
    positions, overlaps = x.new_tensor(candidates, dtype=torch.long).T
    start_kwargs = start_kwargs or {}
    if q is not None:
      start_kwargs = {**start_kwargs, "q": q}
    logits = self.start_logits(
      x, visible, positions[None], overlaps[None], **start_kwargs,
    )
    pick = self.choose_start(logits[0], overlaps, **thresholds)
    if not pick:
      return None
    left = positions[pick - 1 : pick]
    end = self.predict_end(x, visible, left, h, summaries, q=q)
    return candidates[pick - 1][0], end.item()

class TwoStageEndHead(nn.Module):
  def __init__(self, d=512, d_span=256, min_copy=MIN_COPY):
    super().__init__()
    self.min_copy = min_copy
    self.register_buffer("offsets", torch.arange(BLOCK_SIZE), persistent=False)
    span_dim = d if d_span is None else d_span
    self.mlp_span = None if d_span is None else GatedMLP(d, 512, span_dim)
    self.mlp_u = GatedMLP(2 * d, 512, span_dim)
    self.phi_same = nn.Parameter(torch.zeros(2 * span_dim))
    self.h_eos = nn.Parameter(torch.zeros(span_dim))
    self.mlp_r_chunk = GatedMLP(7 * span_dim, 512)
    self.mlp_r_tok = GatedMLP(5 * span_dim, 512)

  def span_features(self, x):
    return x if self.mlp_span is None else self.mlp_span(x)

  def _slice(self, features, start, stop):
    positions = start[:, None] + self.offsets
    values = features[positions.minimum(stop[:, None] - 1)]
    return values, positions < stop[:, None]

  def _boundary(self, h, positions, visible):
    values = h[positions.minimum(visible[:, None] - 1)]
    return torch.where(
      (positions < visible[:, None])[..., None], values, self.h_eos,
    )

  @staticmethod
  def _replace_block(blocks, indices, values):
    indices = indices[:, None, None].expand(-1, 1, values.shape[-1])
    return blocks.scatter(1, indices, values[:, None])

  def end_blocks(self, x, h, visible, left, h_sums, h_maxes, *, q=None):
    query = x[visible - 1] if q is None else q
    u = self.mlp_u(torch.cat((query, x[left]), dim=-1))
    starts = torch.arange(len(h_sums), device=x.device) * BLOCK_SIZE
    lo = torch.maximum(left[:, None], starts)
    hi = torch.minimum(visible[:, None], starts + BLOCK_SIZE)
    counts = (hi - lo).clamp_min(0)
    start_block, tail = left // BLOCK_SIZE, (visible - 1) // BLOCK_SIZE

    sums = h_sums[None].expand(len(visible), -1, -1)
    maxes = h_maxes[None].expand(len(visible), -1, -1)
    # The first and last blocks may be clipped by left and visible.
    batch = torch.arange(len(visible), device=x.device)
    for block in (start_block, tail):
      values, mask = self._slice(h, lo[batch, block], hi[batch, block])
      sums = self._replace_block(
        sums, block, values.masked_fill(~mask[..., None], 0).sum(1),
      )
      maxes = self._replace_block(
        maxes, block, values.masked_fill(~mask[..., None], -torch.inf).amax(1),
      )

    empty = (counts == 0)[..., None]
    sums = sums.masked_fill(empty, 0)
    maxes = maxes.masked_fill(empty, -torch.inf)
    before_n = F.pad(counts.cumsum(1)[:, :-1], (1, 0))
    before_sum = F.pad(sums.cumsum(1)[:, :-1], (0, 0, 1, 0))
    before_max = F.pad(
      maxes.cummax(1).values[:, :-1], (0, 0, 1, 0), value=-torch.inf,
    )
    before = torch.cat((
      before_sum / before_n.clamp_min(1)[..., None], before_max,
    ), dim=-1)
    before = torch.where((before_n == 0)[..., None], self.phi_same, before)
    block_feat = torch.cat((
      sums / counts.clamp_min(1)[..., None], maxes.masked_fill(empty, 0),
    ), dim=-1)
    left_edge = h[lo.minimum(visible[:, None] - 1)]
    right_edge = self._boundary(h, hi, visible)
    features = torch.cat((
      u[:, None].expand(-1, len(starts), -1), before, block_feat,
      left_edge, right_edge,
    ), dim=-1)
    valid = (counts > 0) & (hi >= left[:, None] + self.min_copy)
    scores = self.mlp_r_chunk(features).squeeze(-1)
    scores = scores.masked_fill(~valid, -torch.inf)
    return scores, (u, before_n, before_sum, before_max)

  def end_tokens(self, h, visible, left, blocks, prefix):
    u, before_n, before_sum, before_max = prefix
    batch = torch.arange(len(visible), device=h.device)
    positions = blocks[:, None] * BLOCK_SIZE + self.offsets
    values = h[positions.minimum(visible[:, None] - 1)]
    inside = (positions >= left[:, None]) & (positions < visible[:, None])
    n = before_n[batch, blocks, None] + inside.cumsum(1)
    sums = (
      before_sum[batch, blocks, None]
      + values.masked_fill(~inside[..., None], 0).cumsum(1)
    )
    maxes = values.masked_fill(~inside[..., None], -torch.inf).cummax(1).values
    maxes = torch.maximum(before_max[batch, blocks, None], maxes)
    span = torch.cat((
      sums / n.clamp_min(1)[..., None],
      maxes.masked_fill((n == 0)[..., None], 0),
    ), dim=-1)
    right_edge = self._boundary(h, positions + 1, visible)
    features = torch.cat((
      u[:, None].expand_as(values), span, values, right_edge,
    ), dim=-1)
    scores = self.mlp_r_tok(features).squeeze(-1)
    valid = inside & (positions >= left[:, None] + self.min_copy - 1)
    return scores.masked_fill(~valid, -torch.inf)

  def predict(
    self, x, h, visible, left, summaries, *, top_blocks=1, end_cost_ratio=None,
    q=None,
  ):
    scores, prefix = self.end_blocks(x, h, visible, left, *summaries, q=q)
    if end_cost_ratio is not None:
      return self._predict_throughput(
        h, visible, left, scores, prefix, top_blocks, end_cost_ratio,
      )
    if top_blocks == 1:
      blocks = scores.argmax(1)
      tokens = self.end_tokens(h, visible, left, blocks, prefix).argmax(1)
      return blocks * BLOCK_SIZE + tokens + 1
    block_lp, blocks = scores.log_softmax(1).topk(
      min(top_blocks, scores.shape[1]), dim=1,
    )
    k = blocks.shape[1]

    def repeat(tensor):
      return tensor.repeat_interleave(k, dim=0)

    tokens = self.end_tokens(
      h, repeat(visible), repeat(left), blocks.flatten(),
      tuple(repeat(p) for p in prefix),
    )
    # Fewer than k legal blocks produces all-masked token rows.
    valid = block_lp.isfinite()
    tokens = tokens.masked_fill(~valid.flatten()[:, None], 0)
    joint = block_lp[..., None] + tokens.log_softmax(1).view(*blocks.shape, -1)
    best = joint.flatten(1).argmax(1)
    block = blocks.gather(1, (best // BLOCK_SIZE)[:, None]).squeeze(1)
    return block * BLOCK_SIZE + best % BLOCK_SIZE + 1

  def _predict_throughput(
    self, h, visible, left, scores, prefix, top_blocks, end_cost_ratio,
  ):
    dtype = torch.promote_types(scores.dtype, torch.float32)
    block_p = scores.softmax(1, dtype=dtype)
    block_surv = block_p.flip(1).cumsum(1).flip(1)
    after_block = F.pad(block_surv[:, 1:], (0, 1))
    starts = torch.arange(scores.size(1), device=h.device) * BLOCK_SIZE
    lo = left[:, None].maximum(starts)
    hi = visible[:, None].minimum(starts + BLOCK_SIZE)
    counts = (hi - lo).clamp_min(0)
    # Approximate each earlier block's own endpoints as uniform in its span.
    delta = counts * after_block + (counts + 1) * 0.5 * block_p
    before_exp = F.pad(delta.cumsum(1)[:, :-1], (1, 0))

    k = min(top_blocks, scores.size(1))
    if k == 1:
      blocks = scores.argmax(1, keepdim=True)
    else:
      blocks = scores.topk(k, dim=1).indices
    legal = scores.gather(1, blocks).isfinite().flatten()[:, None]
    flat_blocks = blocks.flatten()

    def repeat(tensor):
      return tensor if k == 1 else tensor.repeat_interleave(k, dim=0)

    cand_visible, cand_left = repeat(visible), repeat(left)
    tokens = self.end_tokens(
      h, cand_visible, cand_left, flat_blocks, tuple(map(repeat, prefix)),
    )
    # Top-k can include all-masked rows if there are fewer legal blocks.
    tok_p = tokens.masked_fill(~legal, 0).softmax(1, dtype=dtype)
    in_surv = tok_p.flip(1).cumsum(1).flip(1)

    def select(values):
      return values.gather(1, blocks).reshape(-1, 1)

    positions = flat_blocks[:, None] * BLOCK_SIZE + self.offsets
    lengths = positions - cand_left[:, None] + 1
    inside = (lengths > 0) & (positions < cand_visible[:, None])
    survival = select(after_block) + select(block_p) * in_surv
    survival = survival.masked_fill(~inside, 0)
    exp_acc = 1 + select(before_exp) + survival.cumsum(1)
    cost = 1 + end_cost_ratio * lengths.clamp_min(1).to(dtype)
    utility = exp_acc / cost
    valid = legal & inside & (lengths >= self.min_copy)
    best = utility.masked_fill(~valid, -torch.inf)
    best = best.reshape(len(left), k * BLOCK_SIZE).argmax(1, keepdim=True)
    ends = positions.reshape(len(left), k * BLOCK_SIZE).gather(1, best)
    return ends.squeeze(1) + 1

class TwoStageLocator(FeatureEncoder):
  top_end_blocks = 1
  end_cost_ratio = None

  def __init__(self, d_model, d, d_span, min_copy):
    super().__init__(d_model, d)
    self.min_copy = min_copy
    self.end_head = TwoStageEndHead(d, d_span, min_copy)

  def predict_end(self, x, visible, left, h=None, summaries=None, *, q=None):
    if h is None:
      h = self.end_head.span_features(x)
    if summaries is None:
      summaries = summarize_blocks(h)
    return self.end_head.predict(
      x, h, visible, left, summaries, top_blocks=self.top_end_blocks,
      end_cost_ratio=self.end_cost_ratio, q=q,
    )


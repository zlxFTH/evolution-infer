import torch
from torch import nn
import torch.nn.functional as F

from ..model.mlp import GatedMLP
from .encoder import MIN_COPY, FeatureEncoder, Anchors

BLOCK_SIZE = 32

def summarize_blocks(h):
  pad = (-len(h)) % BLOCK_SIZE
  shape = (-1, BLOCK_SIZE, h.shape[-1])
  sums = F.pad(h, (0, 0, 0, pad)).reshape(shape).sum(1)
  maxes = F.pad(h, (0, 0, 0, pad), value=-torch.inf).reshape(shape).amax(1)
  return sums, maxes

class BlockCache:
  def __init__(self, features):
    self.features = features
    blocks = (len(features) + BLOCK_SIZE - 1) // BLOCK_SIZE
    self.sums = features.new_empty((blocks, features.shape[-1]))
    self.maxes = torch.empty_like(self.sums)

  def update(self, start, end):
    block = start // BLOCK_SIZE
    sums, maxes = summarize_blocks(self.features[block * BLOCK_SIZE : end])
    self.sums[block : block + len(sums)] = sums
    self.maxes[block : block + len(maxes)] = maxes

  def summaries(self, visible):
    blocks = (visible + BLOCK_SIZE - 1) // BLOCK_SIZE
    return self.sums[:blocks], self.maxes[:blocks]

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
    self.mlp_r_chunk = GatedMLP(7 * span_dim, 512, 1)
    self.mlp_r_tok = GatedMLP(5 * span_dim, 512, 1)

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
    # The shortlist can include all-masked rows if too few blocks are legal.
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

class TwoStageRLocator(FeatureEncoder):
  top_end_blocks = 1
  end_cost_ratio = 0.0023
  use_query_encoder = False

  def __init__(self, d_model=5120, d=512, d_span=None, min_copy=MIN_COPY):
    super().__init__(d_model, d)
    self.min_copy = min_copy
    self.end_head = TwoStageEndHead(d, d_span, min_copy)

  def encode_query(self, hidden):
    return None

  def new_session(self, prompt_ids, max_new_tokens):
    return RSession(self, prompt_ids, max_new_tokens)

  def prepare_eval(self, x):
    h = self.end_head.span_features(x)
    return h, summarize_blocks(h)

  def predict_end(
    self, x, visible, left, h=None, summaries=None, *, cache=None, q=None,
  ):
    if cache is not None:
      h, summaries = cache
    if h is None:
      h = self.end_head.span_features(x)
    if summaries is None:
      summaries = summarize_blocks(h)
    return self.end_head.predict(
      x, h, visible, left, summaries, top_blocks=self.top_end_blocks,
      end_cost_ratio=self.end_cost_ratio, q=q,
    )

  @torch.no_grad()
  def locate(self, x, left, h=None, summaries=None, *, cache=None, q=None):
    visible = x.new_tensor([len(x)], dtype=torch.long)
    left = x.new_tensor([left], dtype=torch.long)
    return self.predict_end(
      x, visible, left, h, summaries, cache=cache, q=q,
    ).item()

  def loss(self, x, anchors, *, q=None):
    batch = Anchors(x, anchors)
    visible, left, right = batch.ends()
    if not len(left):
      return {k: x.new_zeros(()) for k in ("end_block", "end_tok")}
    if q is not None and len(q) == len(batch.positive):
      if not batch.positive.all():
        q = q[batch.positive]
    block, offset = (right - 1) // BLOCK_SIZE, (right - 1) % BLOCK_SIZE
    head = self.end_head
    h = head.span_features(x)
    scores, prefix = head.end_blocks(
      x, h, visible, left, *summarize_blocks(h), q=q,
    )
    tokens = head.end_tokens(h, visible, left, block, prefix)
    return {"end_block": ce(scores, block), "end_tok": ce(tokens, offset)}

class RSession:
  def __init__(self, model, prompt_ids, max_new_tokens):
    self.model = model
    self.prompt_len = len(prompt_ids)
    self.visible = 0
    weight = model.out_norm.weight
    capacity = self.prompt_len + max_new_tokens
    self.x = weight.new_empty((capacity, weight.numel()))
    head = model.end_head
    features = self.x
    if head.mlp_span is not None:
      features = head.h_eos.new_empty((capacity, head.h_eos.numel()))
    self.end_cache = BlockCache(features)

  @torch.no_grad()
  def commit(self, ids, hidden):
    if not len(ids):
      return
    start = self.visible
    end = start + len(ids)
    x = self.model(hidden)
    self.x[start:end] = x
    if self.model.end_head.mlp_span is not None:
      self.end_cache.features[start:end] = self.model.end_head.mlp_span(x)
    self.end_cache.update(start, end)
    self.visible = end

  @torch.no_grad()
  def locate(self, left):
    v = self.visible
    sums, maxes = self.end_cache.summaries(v)
    h = self.end_cache.features[:v]
    return self.model.locate(self.x[:v], left, h, (sums, maxes))

def ce(logits, targets):
  return F.cross_entropy(
    logits, targets, reduction="sum", ignore_index=-100,
  )

import torch

from ..common import BLOCK_SIZE, MIN_COPY, GatedMLP, TwoStageLocator
from ..common import choose_class, start_with_no_copy, summarize_blocks
from .session import Session

class CopyLocator(TwoStageLocator):
  def __init__(self, d_model=5120, d=512, d_span=None, min_copy=MIN_COPY):
    # Accept d_span for compatibility with shared constructor arguments.
    super().__init__(d_model, d, None, min_copy)
    self.mlp_start_block = GatedMLP(3 * d, 512)
    self.mlp_no_copy = GatedMLP(d + 2, 256)
    self.mlp_start_tok = GatedMLP(2 * d, 512)
    self.register_buffer("offsets", torch.arange(BLOCK_SIZE), persistent=False)

  def new_session(
    self, prompt_ids, max_new_tokens, *, cot_end_ids=(), min_start_prob=0.,
  ):
    return Session(
      self, prompt_ids, max_new_tokens, cot_end_ids, min_start_prob,
    )

  def start_blocks(self, x, visible, summaries=None):
    sums, maxes = summarize_blocks(x) if summaries is None else summaries
    starts = torch.arange(len(sums), device=x.device) * BLOCK_SIZE
    counts = (visible[:, None] - starts).clamp(0, BLOCK_SIZE)
    tail = (visible - 1) // BLOCK_SIZE
    positions = tail[:, None] * BLOCK_SIZE + self.offsets
    tail_values = x[positions.minimum(visible[:, None] - 1)]
    outside = (positions >= visible[:, None])[..., None]

    def with_tail(full, partial):
      indices = tail[:, None, None].expand(-1, 1, x.size(1))
      return full[None].expand(len(visible), -1, -1).scatter(
        1, indices, partial[:, None],
      )

    sums = with_tail(sums, tail_values.masked_fill(outside, 0).sum(1))
    tail_max = tail_values.masked_fill(outside, -torch.inf).amax(1)
    maxes = with_tail(maxes, tail_max)
    means = sums / counts.clamp_min(1)[..., None]
    q = x[visible - 1]
    valid = starts <= visible[:, None] - self.min_copy
    features = torch.cat((
      q[:, None].expand_as(means), means,
      maxes.masked_fill(~valid[..., None], 0),
    ), dim=-1)
    scores = self.mlp_start_block(features).squeeze(-1)
    return start_with_no_copy(self.mlp_no_copy, q, scores, valid)

  def start_tokens(self, x, visible, blocks):
    positions = blocks[:, None] * BLOCK_SIZE + self.offsets
    values = x[positions.minimum(visible[:, None] - 1)]
    query = x[visible - 1, None].expand_as(values)
    scores = self.mlp_start_tok(torch.cat((query, values), dim=-1)).squeeze(-1)
    valid = positions <= visible[:, None] - self.min_copy
    return scores.masked_fill(~valid, -torch.inf)

  def locate(self, x, summaries, min_start_prob):
    visible = x.new_tensor([len(x)], dtype=torch.long)
    scores = self.start_blocks(x, visible, summaries)
    block = choose_class(scores[0], min_start_prob) - 1
    if block < 0:
      return None
    blocks = visible.new_full((1,), block)
    left = block * BLOCK_SIZE + self.start_tokens(x, visible, blocks).argmax(1)
    end = self.predict_end(x, visible, left, x, summaries)
    return left.item(), end.item()

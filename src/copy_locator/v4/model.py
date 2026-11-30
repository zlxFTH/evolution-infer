import torch
import torch.nn.functional as F

from ..common import MIN_COPY, CandidateStart, GatedMLP, TwoStageLocator
from ..common import feature_prefix, score_stats, window_means
from .session import Session

RIGHT_WINDOWS = (8, 256)
TOP_END_BLOCKS = 4

class CopyLocator(CandidateStart, TwoStageLocator):
  top_end_blocks = TOP_END_BLOCKS

  def __init__(self, d_model=5120, d=512, d_span=256, min_copy=MIN_COPY):
    super().__init__(d_model, d, d_span, min_copy)
    self.mlp_start = GatedMLP(5 * d + 1, 512)
    self.mlp_no_copy = GatedMLP(d + 4, 256)

  def new_session(
    self, prompt_ids, max_new_tokens, *, cot_end_ids=(), hot_threshold=0.5,
    cold_threshold=0.7,
  ):
    return Session(
      self, prompt_ids, max_new_tokens, cot_end_ids,
      hot_threshold=hot_threshold, cold_threshold=cold_threshold,
    )

  def start_logits(self, x, visible, positions, overlaps, *, prefix=None):
    prefix = feature_prefix(x) if prefix is None else prefix
    valid = (positions >= 0) & (positions <= visible[:, None] - self.min_copy)
    safe = positions.clamp_min(0).minimum(visible[:, None] - 1)
    q, values = x[visible - 1], x[safe]
    prev = x[(safe - 1).clamp_min(0)].masked_fill((safe == 0)[..., None], 0)
    windows = (
      window_means(prefix, safe, visible[:, None], w).to(x.dtype)
      for w in RIGHT_WINDOWS
    )
    suffix = overlaps.to(x.dtype).log1p()[..., None]
    features = torch.cat((
      q[:, None].expand_as(values), values, prev, *windows, suffix,
    ), dim=-1)
    scores = self.mlp_start(features).squeeze(-1)
    best, mean = score_stats(scores, valid)
    masked = scores.masked_fill(~valid, -torch.inf)
    runner_up = F.pad(masked, (0, 1), value=-torch.inf).topk(2, dim=1).values
    second = torch.where(valid.sum(1) > 1, runner_up[:, 1], best)
    stats = torch.stack((best, mean, best - mean, best - second), dim=1)
    no_copy = self.mlp_no_copy(torch.cat((q, stats), dim=1))
    return torch.cat((no_copy, masked), dim=1)

  def choose_start(
    self, logits, overlaps, *, hot_threshold=0.5, cold_threshold=0.7,
  ):
    pick = logits[1:].argmax()
    # A matching left context at the winning source is a hot continuation.
    hot = overlaps.gather(0, pick.view(1))[0] > 0
    threshold = torch.where(hot, hot_threshold, cold_threshold)
    copy_prob = logits[1:].logsumexp(0).sub(logits[0]).sigmoid()
    return (pick + 1).masked_fill(copy_prob < threshold, 0).item()

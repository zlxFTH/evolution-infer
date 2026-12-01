import torch
import torch.nn.functional as F

from ..common import MIN_COPY, CandidateStart, GatedMLP, TwoStageLocator
from ..common import feature_prefix, score_stats, window_means
from ..v3.model import PreProjectedMLP
from .session import Session

class CopyLocator(CandidateStart, TwoStageLocator):
  start_threshold = 0.5
  end_cost_ratio = 0.005
  right_window = 256
  top_end_blocks = 4

  def __init__(self, d_model=5120, d=512, d_span=None, min_copy=MIN_COPY):
    super().__init__(d_model, d, None, min_copy)
    self.mlp_start = PreProjectedMLP(d, 512, cand_dim=4 * d)
    self.mlp_no_copy = GatedMLP(d + 5, 256)

  def new_session(
    self, prompt_ids, max_new_tokens, *, cot_end_ids=(), min_start_prob=None,
  ):
    return Session(
      self, prompt_ids, max_new_tokens, cot_end_ids,
      min_start_prob=min_start_prob,
    )

  def candidate_features(self, x, prefix, positions, visible):
    prev = x[(positions - 1).clamp_min(0)]
    prev = prev.masked_fill((positions == 0)[..., None], 0)
    windows = (
      window_means(prefix, positions, visible, w).to(x.dtype)
      for w in (8, self.right_window)
    )
    return torch.cat((x[positions], prev, *windows), dim=-1)

  def start_logits(
    self, x, visible, positions, overlaps, *, prefix=None, projected=None,
  ):
    q = x[visible - 1]
    valid = (positions >= 0) & (positions <= visible[:, None] - self.min_copy)
    suffix = overlaps.to(x.dtype).log1p()[..., None]
    if projected is None:
      prefix = feature_prefix(x) if prefix is None else prefix
      safe = positions.clamp_min(0).minimum(visible[:, None] - 1)
      candidates = self.candidate_features(x, prefix, safe, visible[:, None])
      query = q[:, None].expand(-1, positions.size(1), -1)
      features = torch.cat((query, suffix, candidates), dim=-1)
      scores = self.mlp_start(features)
    else:
      scores = self.mlp_start.score_projected(q, suffix, *projected)
    scores = scores.squeeze(-1)
    best, mean = score_stats(scores, valid)
    masked = scores.masked_fill(~valid, -torch.inf)
    runner_up = F.pad(masked, (0, 1), value=-torch.inf).topk(2, dim=1).values
    has_second = (valid.sum(1) > 1).to(scores.dtype)
    gap = torch.where(has_second > 0, best - runner_up[:, 1], 0.)
    stats = torch.stack((best, mean, best - mean, gap, has_second), dim=1)
    no_copy = self.mlp_no_copy(torch.cat((q, stats), dim=1))
    return torch.cat((no_copy, masked), dim=1)

  def choose_start(self, logits, overlaps, *, min_start_prob=None):
    if min_start_prob is None:
      min_start_prob = self.start_threshold
    pick = logits[1:].argmax()
    copy_prob = logits[1:].logsumexp(0).sub(logits[0]).sigmoid()
    return (pick + 1).masked_fill(copy_prob < min_start_prob, 0).item()

import torch
import torch.nn.functional as F

from ..common import MIN_COPY, CandidateStart, GatedMLP, TwoStageLocator
from ..common import feature_prefix, start_with_no_copy, window_means
from .session import RIGHT_WINDOW, Session

class PreProjectedMLP(GatedMLP):
  def __init__(self, d, hidden_dim):
    super().__init__(3 * d + 1, hidden_dim)
    self.d = d

  def projection_weights(self):
    # Fold the RMSNorm gain into the weights; apply the RMS scale at query.
    weights = torch.cat((self.gate.weight, self.up.weight), dim=0)
    weights = weights * (1 + self.norm.weight)
    sizes = (self.d, 2 * self.d, 1)
    return tuple(w.contiguous() for w in weights.split(sizes, dim=1))

  def project_candidates(self, candidates, weights):
    projection = F.linear(candidates, weights)
    return projection, candidates.float().square().sum(-1, keepdim=True)

  def score_projected(
    self, q, overlaps, projection, squares, query_w, suffix_w,
  ):
    query = F.linear(q, query_w)
    suffix = F.linear(overlaps, suffix_w)
    total_sq = squares + q.float().square().sum(-1)[:, None, None]
    total_sq = total_sq + overlaps.float().square()
    scale = (total_sq / self.gate.in_features + self.norm.eps).rsqrt()
    hidden = (query[:, None] + projection + suffix) * scale.to(q.dtype)
    gate, up = hidden.chunk(2, -1)
    return self.down(F.silu(gate) * up)

class CopyLocator(CandidateStart, TwoStageLocator):
  start_threshold = 0.6

  def __init__(self, d_model=5120, d=512, d_span=256, min_copy=MIN_COPY):
    super().__init__(d_model, d, d_span, min_copy)
    self.mlp_start = PreProjectedMLP(d, 512)
    self.mlp_no_copy = GatedMLP(d + 2, 256)

  def new_session(
    self, prompt_ids, max_new_tokens, *, cot_end_ids=(), min_start_prob=None,
  ):
    return Session(
      self, prompt_ids, max_new_tokens, cot_end_ids,
      min_start_prob=min_start_prob,
    )

  def candidate_features(self, x, prefix, positions, visible):
    right = window_means(prefix, positions, visible, RIGHT_WINDOW).to(x.dtype)
    return torch.cat((x[positions], right), dim=-1)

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
      features = torch.cat((query, candidates, suffix), dim=-1)
      scores = self.mlp_start(features)
    else:
      scores = self.mlp_start.score_projected(q, suffix, *projected)
    return start_with_no_copy(self.mlp_no_copy, q, scores.squeeze(-1), valid)

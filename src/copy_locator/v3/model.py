import torch
import torch.nn.functional as F

from ..common import MIN_COPY, CandidateStart, GatedMLP, TwoStageLocator
from ..common import feature_prefix, start_with_no_copy, window_means
from .session import RIGHT_WINDOW, Session

class PreProjectedMLP(GatedMLP):
  def __init__(self, d, hidden_dim, cand_dim=None):
    cand_dim = 2 * d if cand_dim is None else cand_dim
    super().__init__(d + 1 + cand_dim, hidden_dim)
    self.d = d
    self.cand_dim = cand_dim

  def projection_weights(self):
    # Fold the RMSNorm gain into the weights; apply the RMS scale at query.
    weights = torch.cat((self.gate.weight, self.up.weight), dim=0)
    weights = weights * (1 + self.norm.weight)
    sizes = (self.d, 1, self.cand_dim)
    query_w, suffix_w, candidate_w = weights.split(sizes, dim=1)
    return query_w.contiguous(), candidate_w.contiguous(), suffix_w.contiguous()

  def project_candidates(self, candidates, weights):
    projection = F.linear(candidates, weights)
    return projection, candidates.float().square().sum(-1, keepdim=True)

  def score_projected(
    self, q, overlaps, projection, squares, query_w, suffix_w,
  ):
    query = F.linear(q, query_w)
    suffix = F.linear(overlaps, suffix_w)
    query_sq = q.float().square().sum(-1)[:, None, None]
    total_sq = query_sq + overlaps.float().square() + squares
    scale = (total_sq / self.gate.in_features + self.norm.eps).rsqrt()
    hidden = (query[:, None] + suffix + projection) * scale.to(q.dtype)
    gate, up = hidden.chunk(2, -1)
    return self.down(F.silu(gate) * up)

class CopyLocator(CandidateStart, TwoStageLocator):
  end_cost_ratio = 0.0023

  def __init__(
    self, d_model=5120, d=512, d_span=None, min_copy=MIN_COPY,
    right_window=RIGHT_WINDOW,
  ):
    super().__init__(d_model, d, None, min_copy)
    self.right_window = right_window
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
    right = window_means(
      prefix, positions, visible, self.right_window,
    ).to(x.dtype)
    return torch.cat((x[positions], right), dim=-1)

  def start_logits(
    self, x, visible, positions, overlaps, *, prefix=None, projected=None,
    q=None,
  ):
    q = x[visible - 1] if q is None else q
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
    return start_with_no_copy(self.mlp_no_copy, q, scores.squeeze(-1), valid)

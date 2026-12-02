import torch

from ..common import MIN_COPY, CandidateStart, FeatureEncoder, GatedMLP
from .session import Session

class CopyLocator(CandidateStart, FeatureEncoder):
  def __init__(self, d_model=5120, d=512, d_span=None, min_copy=MIN_COPY):
    # Accept d_span for the shared factory API without changing u's dimension.
    super().__init__(d_model, d)
    self.min_copy = min_copy
    self.mlp_start = GatedMLP(2 * d + 1, 512)
    self.mlp_no_copy = GatedMLP(d + 2, 256)
    self.mlp_u = GatedMLP(2 * d, 512, d)
    self.mlp_end = GatedMLP(5 * d, 512)

  def new_session(
    self, prompt_ids, max_new_tokens, *, cot_end_ids=(), min_start_prob=None,
  ):
    return Session(
      self, prompt_ids, max_new_tokens, cot_end_ids,
      min_start_prob=min_start_prob,
    )

  def end_logits(self, x, visible, left):
    first = x[left]
    u = self.mlp_u(torch.cat((x[visible - 1], first), dim=-1))
    positions = torch.arange(len(x), device=x.device)
    counts = positions - left[:, None] + 1
    inside = (counts > 0) & (positions < visible[:, None])
    last = x[None].expand(len(left), -1, -1)
    sums = last.masked_fill(~inside[..., None], 0).cumsum(1)
    maxes = last.masked_fill(~inside[..., None], -torch.inf).cummax(1).values
    means = sums / counts.clamp_min(1)[..., None]
    features = torch.cat((
      u[:, None].expand(-1, len(x), -1), means,
      maxes.masked_fill(~inside[..., None], 0),
      first[:, None].expand_as(last), last,
    ), dim=-1)
    scores = self.mlp_end(features).squeeze(-1)
    return scores.masked_fill(~(inside & (counts >= self.min_copy)), -torch.inf)

  def predict_end(self, x, visible, left, _h=None, _summaries=None, *, q=None):
    return self.end_logits(x, visible, left).argmax(1) + 1

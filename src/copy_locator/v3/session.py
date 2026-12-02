from bisect import bisect_left

import torch

from ..session import RightWindowSession

RIGHT_WINDOW = 256

class PreProj:
  @torch.no_grad()
  def __init__(self, session):
    self.session = session
    layer = session.model.mlp_start
    self.query_w, self.candidate_w, self.suffix_w = layer.projection_weights()
    self.projections = session.x.new_empty(
      (len(session.x), 2 * layer.up.out_features),
    )
    self.squares = session.x.new_empty((len(session.x), 1), dtype=torch.float32)
    self.ready = 0

  def project(self, positions, end):
    session = self.session
    features = session.model.candidate_features(
      session.x, session.prefix, positions, positions.new_full((), end),
    )
    return session.model.mlp_start.project_candidates(
      features, self.candidate_w,
    )

  def update(self, end):
    right_window = getattr(self.session.model, "right_window", RIGHT_WINDOW)
    ready = end - right_window + 1
    if ready <= self.ready:
      return
    positions = torch.arange(self.ready, ready, device=self.projections.device)
    projected, squares = self.project(positions, end)
    self.projections[self.ready:ready] = projected
    self.squares[self.ready:ready] = squares
    self.ready = ready

  def gather(self, candidates, end):
    positions = [pos for pos, _ in candidates]
    split = bisect_left(positions, self.ready)
    indices = self.projections.new_tensor(positions, dtype=torch.long)
    projection = self.projections[indices[:split]]
    squares = self.squares[indices[:split]]
    if split < len(positions):
      p, s = self.project(indices[split:], end)
      projection = torch.cat((projection, p))
      squares = torch.cat((squares, s))
    return projection[None], squares[None], self.query_w, self.suffix_w

class Session(RightWindowSession):
  def __init__(
    self, model, prompt_ids, max_new_tokens, cot_end_ids, **thresholds,
  ):
    super().__init__(
      model, prompt_ids, max_new_tokens, cot_end_ids, **thresholds,
    )
    self.preproj = PreProj(self)

  def update(self, end, generated):
    super().update(end, generated)
    self.preproj.update(end)

  def start_kwargs(self, candidates):
    return {"projected": self.preproj.gather(candidates, self.visible)}

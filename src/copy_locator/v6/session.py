from bisect import bisect_left

import torch

from ..session import IndexedSession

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

  def project(self, positions):
    return self.session.model.mlp_start.project_candidates(
      self.session.x[positions], self.candidate_w,
    )

  def update(self, end):
    if end <= self.ready:
      return
    positions = torch.arange(self.ready, end, device=self.projections.device)
    projected, squares = self.project(positions)
    self.projections[self.ready:end] = projected
    self.squares[self.ready:end] = squares
    self.ready = end

  def gather(self, candidates):
    positions = [pos for pos, _ in candidates]
    split = bisect_left(positions, self.ready)
    indices = self.projections.new_tensor(positions, dtype=torch.long)
    projection = self.projections[indices[:split]]
    squares = self.squares[indices[:split]]
    if split < len(positions):
      p, s = self.project(indices[split:])
      projection = torch.cat((projection, p))
      squares = torch.cat((squares, s))
    return projection[None], squares[None], self.query_w, self.suffix_w

class Session(IndexedSession):
  def __init__(
    self, model, prompt_ids, max_new_tokens, cot_end_ids, **thresholds,
  ):
    super().__init__(
      model, prompt_ids, max_new_tokens, cot_end_ids, **thresholds,
    )
    self.preproj = PreProj(self)
    head_dim = model.d_attn // model.n_heads
    shape = (len(self.x), model.n_heads, head_dim)
    self.k_rot = self.x.new_empty(shape)
    self.v = self.x.new_empty(shape)
    self.last_q = None

  @torch.no_grad()
  def commit(self, ids, hidden, *, segments=None):
    if not len(ids):
      return
    if segments is None:
      n_prompt = max(0, min(len(ids), self.prompt_len - self.visible))
      segments = self.stage.segments(ids[:n_prompt], prompt=True)
      segments += self.stage.segments(ids[n_prompt:])
    seg_ids = self.x.new_tensor(segments, dtype=torch.long)
    encoded = self.model.encode_step(hidden, seg_ids)
    q = self.model.encode_query([h[-1:] for h in hidden], seg_ids[-1:])
    self.commit_encoded(ids, encoded, query=q)

  @torch.no_grad()
  def commit_encoded(self, ids, encoded, *, query=None):
    start = self.visible
    end = start + len(ids)
    if start < end:
      k_rot, v = self.model.project_kv(encoded, start_pos=start)
      self.k_rot[start:end] = k_rot
      self.v[start:end] = v
    super().commit_encoded(ids, encoded)
    if query is not None:
      self.last_q = query[-1:]

  def update(self, end, generated):
    super().update(end, generated)
    self.preproj.update(end)

  def start_kwargs(self, candidates):
    return {
      "projected": self.preproj.gather(candidates),
      "kv": (self.k_rot[:self.visible], self.v[:self.visible]),
    }

  def locate(self, next_id):
    candidates = self.candidates(next_id)
    if not candidates:
      return None
    return self.model.locate(
      self.x[:self.visible], candidates, *self.end_features(),
      start_kwargs=self.start_kwargs(candidates), q=self.last_q,
      **self.thresholds,
    )

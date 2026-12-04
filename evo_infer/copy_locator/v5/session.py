import torch

from ..v3.session import Session as V3Session

class Session(V3Session):
  def __init__(
    self, model, prompt_ids, max_new_tokens, cot_end_ids, **thresholds,
  ):
    super().__init__(
      model, prompt_ids, max_new_tokens, cot_end_ids, **thresholds,
    )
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
    super().commit_encoded(ids, encoded)
    if query is not None:
      self.last_q = query[-1:]

  def locate(self, next_id):
    candidates = self.candidates(next_id)
    if not candidates:
      return None
    return self.model.locate(
      self.x[:self.visible], candidates, *self.end_features(),
      start_kwargs=self.start_kwargs(candidates), q=self.last_q,
      **self.thresholds,
    )

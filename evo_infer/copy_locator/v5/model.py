from ..common import MIN_COPY, FeatureEncoder
from ..v3.session import RIGHT_WINDOW
from ..v4.model import CopyLocator as V4CopyLocator
from .session import Session

class CopyLocator(V4CopyLocator):
  def __init__(
    self, d_model=5120, d=512, d_span=None, min_copy=MIN_COPY,
    right_window=RIGHT_WINDOW,
  ):
    super().__init__(d_model, d, d_span, min_copy, right_window)
    self.query_encoder = FeatureEncoder(d_model, d)

  def encode_query(self, hidden, seg_ids):
    return self.query_encoder(hidden, seg_ids)

  def new_session(
    self, prompt_ids, max_new_tokens, *, cot_end_ids=(), min_start_prob=None,
  ):
    return Session(
      self, prompt_ids, max_new_tokens, cot_end_ids,
      min_start_prob=min_start_prob,
    )

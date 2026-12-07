import torch.nn as nn

from .common import HIDDEN_LAYERS, MIN_COPY
from .l_locator import (
  DEFAULT_L_BACKEND, L_BACKENDS, LLocator, build_l_locator, l_loss,
)
from .r_locator import (
  DEFAULT_R_BACKEND, R_BACKENDS, RLocator, build_r_locator, r_loss,
)
from .session import CopySession

class CopyLocator(nn.Module):
  def __init__(
    self, d_model=5120, d=512, min_copy=MIN_COPY, l_locator=None,
    r_locator=None, l_backend=DEFAULT_L_BACKEND,
    r_backend=DEFAULT_R_BACKEND,
  ):
    super().__init__()
    self.l_locator = l_locator or build_l_locator(
      l_backend, d_model=d_model, d=d, min_copy=min_copy,
    )
    self.r_locator = r_locator or build_r_locator(
      r_backend, d_model=d_model, d=d, min_copy=min_copy,
    )
    self.min_copy = self.l_locator.min_copy

  def new_session(
    self, prompt_ids, max_new_tokens, *, min_start_prob=None,
  ):
    l_session = self.l_locator.new_session(
      prompt_ids, max_new_tokens, min_start_prob=min_start_prob,
    )
    r_session = self.r_locator.new_session(prompt_ids, max_new_tokens)
    return CopySession(l_session, r_session, self.min_copy)

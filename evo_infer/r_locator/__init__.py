from .causal_attn import CausalAttnRLocator
from .encoder import HIDDEN_LAYERS, MIN_COPY
from .full_attn import (
  DEFAULT_WINDOW, N_HEADS, TRAIN_WINDOWS, FullAttnRLocator, FullAttnRSession,
)
from .gdn import GDNRLocator
from .hazard import (
  DEFAULT_MAX_SCAN, EARLY_STOP_EPS, MAX_TRAIN_LEN, SCAN_CHUNK, HazardRSession,
)
from .two_stage import (
  BLOCK_SIZE, RSession, TwoStageRLocator, summarize_blocks,
)

R_BACKENDS = {
  "two_stage": TwoStageRLocator, "full_attn": FullAttnRLocator,
  "causal_attn": CausalAttnRLocator, "gdn": GDNRLocator,
}
DEFAULT_R_BACKEND = "two_stage"

RLocator = TwoStageRLocator

def build_r_locator(backend, **kwargs):
  assert backend in R_BACKENDS
  return R_BACKENDS[backend](**kwargs)

def r_loss(locator, x, anchors, q):
  return locator.loss(x, anchors, q)

__all__ = [
  "BLOCK_SIZE", "HIDDEN_LAYERS", "MIN_COPY", "DEFAULT_WINDOW",
  "TRAIN_WINDOWS", "N_HEADS", "DEFAULT_MAX_SCAN", "MAX_TRAIN_LEN",
  "SCAN_CHUNK", "EARLY_STOP_EPS", "TwoStageRLocator", "FullAttnRLocator",
  "CausalAttnRLocator", "GDNRLocator", "RLocator", "RSession",
  "FullAttnRSession", "HazardRSession", "R_BACKENDS", "DEFAULT_R_BACKEND",
  "build_r_locator", "r_loss", "summarize_blocks",
]

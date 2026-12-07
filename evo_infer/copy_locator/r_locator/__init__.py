from .causal_attn import CausalAttnRLocator
from .full_attn import FullAttnRLocator, FullAttnRSession
from .gdn import GDNRLocator
from .hazard import HazardRSession
from .two_stage import (
  BLOCK_SIZE, RSession, TwoStageRLocator, summarize_blocks,
)

R_BACKENDS = {
  "two_stage": TwoStageRLocator, "full_attn": FullAttnRLocator,
  "causal_attn": CausalAttnRLocator, "gdn": GDNRLocator,
}
DEFAULT_R_BACKEND = "two_stage"

RLocator = TwoStageRLocator

def build_r_locator(backend=DEFAULT_R_BACKEND, **kwargs):
  assert backend in R_BACKENDS
  return R_BACKENDS[backend](**kwargs)

def r_loss(locator, x, anchors, *, q=None):
  return locator.loss(x, anchors, q=q)

__all__ = [
  "BLOCK_SIZE", "TwoStageRLocator", "FullAttnRLocator", "CausalAttnRLocator",
  "GDNRLocator", "RSession", "FullAttnRSession", "HazardRSession",
  "R_BACKENDS", "DEFAULT_R_BACKEND", "RLocator", "build_r_locator", "r_loss",
  "summarize_blocks",
]

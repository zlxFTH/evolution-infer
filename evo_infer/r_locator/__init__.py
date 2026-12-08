from ..common.blocks import GDNBlock
from .encoder import HIDDEN_LAYERS, MIN_COPY
from .gdn import GDNRLocator
from .hazard import (
  DEFAULT_MAX_SCAN, EARLY_STOP_EPS, MAX_TRAIN_LEN, SCAN_CHUNK, HazardRSession,
)

N_HEADS = GDNBlock.N_HEADS
RLocator = GDNRLocator

def r_loss(locator, x, anchors, q):
  return locator.loss(x, anchors, q)

__all__ = [
  "HIDDEN_LAYERS", "MIN_COPY", "N_HEADS", "DEFAULT_MAX_SCAN",
  "MAX_TRAIN_LEN", "SCAN_CHUNK", "EARLY_STOP_EPS", "GDNRLocator",
  "RLocator", "HazardRSession", "r_loss",
]

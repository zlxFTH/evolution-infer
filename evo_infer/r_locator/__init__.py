from ..common.blocks import GDNBlock
from ..common.encoder import HIDDEN_LAYERS, MIN_COPY
from ..common.hazard import (
  EARLY_STOP_EPS, MAX_TRAIN_LEN, SCAN_CHUNK, HazardRSession,
)
from .gdn import GDNRLocator

N_HEADS = GDNBlock.N_HEADS
RLocator = GDNRLocator

def r_loss(locator, x, anchors, q):
  return locator.loss(x, anchors, q)

__all__ = [
  "HIDDEN_LAYERS", "MIN_COPY", "N_HEADS", "MAX_TRAIN_LEN", "SCAN_CHUNK",
  "EARLY_STOP_EPS", "GDNRLocator", "RLocator", "HazardRSession", "r_loss",
]

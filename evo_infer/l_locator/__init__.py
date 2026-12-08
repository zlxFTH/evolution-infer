from .attn import (
  COARSE_WINDOW, N_HEADS, RIGHT_WINDOW, TOP_M, AttnLLocator, LSession,
)
from .encoder import HIDDEN_LAYERS, MIN_COPY
from .index import StartIndex

L_BACKENDS = {"attn": AttnLLocator}
DEFAULT_L_BACKEND = "attn"

LLocator = AttnLLocator

def build_l_locator(backend, **kwargs):
  assert backend in L_BACKENDS
  return L_BACKENDS[backend](**kwargs)

def l_loss(locator, x, tokens, prompt_len, anchors, q, candidates):
  return locator.loss(x, tokens, prompt_len, anchors, q, candidates)

__all__ = [
  "HIDDEN_LAYERS", "MIN_COPY", "COARSE_WINDOW", "RIGHT_WINDOW", "TOP_M",
  "N_HEADS", "AttnLLocator", "LSession", "StartIndex", "L_BACKENDS",
  "DEFAULT_L_BACKEND", "LLocator", "build_l_locator", "l_loss",
]

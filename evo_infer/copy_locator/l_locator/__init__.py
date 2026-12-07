from .attn import AttnLLocator, LSession
from .index import StartIndex

L_BACKENDS = {"attn": AttnLLocator}
DEFAULT_L_BACKEND = "attn"

LLocator = AttnLLocator

def build_l_locator(backend=DEFAULT_L_BACKEND, **kwargs):
  assert backend in L_BACKENDS
  return L_BACKENDS[backend](**kwargs)

def l_loss(
  locator, x, tokens, prompt_len, anchors, *, q=None, candidates=None,
):
  return locator.loss(
    x, tokens, prompt_len, anchors, q=q, candidates=candidates,
  )

__all__ = [
  "AttnLLocator", "LSession", "StartIndex", "L_BACKENDS",
  "DEFAULT_L_BACKEND", "LLocator", "build_l_locator", "l_loss",
]

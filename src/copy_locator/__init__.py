from importlib import import_module

from .common import BLOCK_SIZE, HIDDEN_LAYERS, summarize_blocks
from .decoder import generate_copy_locator
from .v2 import CopyLocator

VERSIONS = ("v0", "v1", "v2", "v3", "v4")

__all__ = [
  "VERSIONS", "create_locator", "get_loss_fn", "generate_copy_locator",
  "HIDDEN_LAYERS", "BLOCK_SIZE", "summarize_blocks", "CopyLocator",
]

def _version_module(version):
  if version not in VERSIONS:
    raise ValueError(f"Unknown copy locator version: {version!r}")
  return import_module(f".{version}", __name__)

def create_locator(version="v2", **kwargs):
  return _version_module(version).CopyLocator(**kwargs)

def get_loss_fn(version="v2"):
  """Return loss(locator, x, tokens, prompt_len, anchors) component sums.

  x holds encoded features; each (t, left, right) anchor sees x[:t].
  Negative anchors use left = right = -1.
  """
  return _version_module(version).loss_fn

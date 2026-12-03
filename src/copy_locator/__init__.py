from importlib import import_module

from .common import BLOCK_SIZE, HIDDEN_LAYERS, summarize_blocks
from .decoder import generate_copy_locator
from .v2 import CopyLocator

VERSIONS = ("v0", "v1", "v2", "v3_128", "v3_256", "v4", "v5", "v6", "v7")
VERSION_CHOICES = (*VERSIONS, "v3")
_V3_WINDOWS = {"v3_128": 128, "v3_256": 256, "v3": 256}

__all__ = [
  "VERSIONS", "VERSION_CHOICES", "create_locator", "get_loss_fn",
  "generate_copy_locator",
  "HIDDEN_LAYERS", "BLOCK_SIZE", "summarize_blocks", "CopyLocator",
]

def _version_module(version):
  if version not in VERSION_CHOICES:
    raise ValueError(f"Unknown copy locator version: {version!r}")
  module = "v3" if version in _V3_WINDOWS else version
  return import_module(f".{module}", __name__)

def create_locator(version="v2", **kwargs):
  locator = _version_module(version).CopyLocator
  if version in _V3_WINDOWS:
    kwargs.setdefault("right_window", _V3_WINDOWS[version])
  return locator(**kwargs)

def get_loss_fn(version="v2"):
  """Return loss(locator, x, tokens, prompt_len, anchors) component sums.

  x holds encoded features; each (t, left, right) anchor sees x[:t].
  Negative anchors use left = right = -1.
  """
  return _version_module(version).loss_fn

import json
from dataclasses import dataclass
from pathlib import Path

from evo_infer.copy_locator import VERSION_CHOICES

MAX_TOKENS = 16384
TOKEN_KEYS = ("prompt_ids", "cot_ids", "output_ids")
DOMAINS = (
  "code", "contract", "literature",
  "claude", "codex", "wildchat", "open_perfectblend",
)

@dataclass
class DecodeStats:
  steps: int = 0
  proposals: int = 0
  drafted_tokens: int = 0
  accepted_tokens: int = 0
  prefill_seconds: float = 0.0
  accepted_spans: list | None = None
  rollbacks: int = 0
  zero_accept_proposals: int = 0

def read_rows(path):
  with path.open(encoding="utf-8") as stream:
    for line in stream:
      if line.strip():
        yield json.loads(line)

def parse_locator_pairs(parser, pairs):
  results = {}
  for pair in pairs:
    version, sep, path = pair.partition("=")
    if not sep or not path or version not in VERSION_CHOICES:
      choices = ", ".join(VERSION_CHOICES)
      parser.error(f"expected VERSION=CHECKPOINT ({choices}), got {pair!r}")
    if version in results:
      parser.error(f"duplicate Locator version: {version}")
    results[version] = Path(path)
  return results

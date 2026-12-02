import json
from pathlib import Path

from copy_locator import VERSION_CHOICES

MAX_TOKENS = 16384
TOKEN_KEYS = ("prompt_ids", "cot_ids", "output_ids")
DOMAINS = (
  "code", "contract", "literature", "random_sequence",
  "claude", "codex", "wildchat", "open_perfectblend",
)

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

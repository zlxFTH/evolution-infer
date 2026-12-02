import io
import json
import sys
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train.build_splits import MAX_TOKENS, SPLITS, build_splits
from scripts.train.build_splits import normalize

def turn(token=2, n=1):
  return dict(prompt_ids=[1] * n, cot_ids=[], output_ids=[token])

def write_jsonl(path, rows):
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("w", encoding="utf-8") as stream:
    for row in rows:
      print(json.dumps(row), file=stream)

class BuildSplitsTest(unittest.TestCase):
  def test_truncates_only_at_turn_boundaries(self):
    first = turn(n=MAX_TOKENS - 1)
    second = turn(n=2)
    row, size = normalize({"turns": [first, second]}, "claude")
    self.assertEqual(size, MAX_TOKENS)
    self.assertEqual(row["turns"], [first])
    self.assertEqual(row["domain"], "claude")
    self.assertEqual(row["id"], normalize(first, "code")[0]["id"])
    self.assertIsNone(normalize(turn(n=MAX_TOKENS), "code"))
    self.assertIsNone(normalize(dict(first, output_ids=[]), "code"))
    self.assertIsNone(normalize({"turns": []}, "claude"))
    self.assertIsNone(normalize(
      {"turns": [dict(first, output_ids=[]), second]}, "claude",
    ))

  def test_source_caps_disjoint_ids_and_repeatability(self):
    with TemporaryDirectory() as tmp:
      data = Path(tmp)
      write_jsonl(data / "copygen_test_code.jsonl", [
        dict(turn(), id="shared"), dict(turn(9), id="shared"),
        dict(turn(), id="test-only"), turn(8), turn(n=MAX_TOKENS),
      ])
      write_jsonl(data / "copygen_train_code.jsonl", [
        dict(turn(), id=f"train:{i}") for i in range(700)
      ] + [dict(turn(9), id="shared"), turn(8)])
      write_jsonl(data / "swe_chat/claude.jsonl", [
        {"id": f"claude:{i}", "turns": [turn(), turn(3)]} for i in range(1100)
      ] + [{"id": "shared", "turns": [turn()]}])
      write_jsonl(data / "swe_chat/codex.jsonl", [
        {"id": f"codex:{i}", "turns": [turn()]} for i in range(20)
      ] + [{"id": "claude:0", "turns": [turn(9)]}])
      write_jsonl(data / "wildchat/chatgpt.jsonl", [
        {"id": f"wild:{i}", "turns": [turn()]} for i in range(2200)
      ])
      paths = [(data / "unified" / f"{split}.jsonl") for split in SPLITS]
      with (
        redirect_stdout(io.StringIO()) as log,
        redirect_stderr(io.StringIO()) as errors,
      ):
        build_splits(data)
        outputs = [p.read_text(encoding="utf-8") for p in paths]
        build_splits(data)
        self.assertEqual(
          outputs, [p.read_text(encoding="utf-8") for p in paths],
        )

    train, valid, test = (
      [json.loads(s) for s in text.splitlines()] for text in outputs
    )
    ids = []
    for rows in (train, valid, test):
      ids.append({row["id"] for row in rows})
      self.assertEqual(len(ids[-1]), len(rows))
    for left, right in combinations(ids, 2):
      self.assertFalse(left & right)
    self.assertIn("shared", ids[-1])
    for rows, expected in zip((train, valid, test), (
      {"code": 450, "claude": 850, "codex": 16, "wildchat": 1700},
      {"code": 60, "claude": 100, "codex": 2, "wildchat": 200},
      {"code": 3, "claude": 100, "codex": 2, "wildchat": 200},
    )):
      self.assertEqual(Counter(row["domain"] for row in rows), expected)
    self.assertIn("warning: missing input", errors.getvalue())
    self.assertIn("claude train: n=850 median=4.0 max=4", log.getvalue())

if __name__ == "__main__":
  unittest.main(verbosity=2)

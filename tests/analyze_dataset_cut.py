import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
OUT_DIR = ROOT / "results"
EOS_ID = 248046
SPLITS = ("train", "valid", "test")
DOMAINS = (
  "code", "contract", "literature", "codex", "claude", "chatgpt", "dspark",
)
LABELS = (
  "code", "contract", "literature", "codex", "claude", "chatgpt", "dspark",
  "Overall",
)
DISPLAY_NAMES = {
  "code": "copygen/code",
  "contract": "copygen/contract",
  "literature": "copygen/literature",
  "codex": "codex",
  "claude": "claude",
  "chatgpt": "chatgpt",
  "dspark": "dspark",
  "Overall": "Overall",
}

BLUE_DARK = "#5B8DB8"
GREEN_DARK = "#5E9E89"
EDGE_COLOR = "#FFFFFF"
GRID_COLOR = "#E2E8F0"
TEXT_COLOR = "#2D3748"

def setup_style():
  preferred = (
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "Noto Sans CJK JP",
    "PingFang SC",
    "WenQuanYi Zen Hei",
    "Hiragino Sans GB",
    "SimHei",
  )
  available = {f.name for f in font_manager.fontManager.ttflist}
  chosen = [name for name in preferred if name in available]
  if chosen:
    plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
  plt.rcParams["axes.unicode_minus"] = False
  plt.rcParams["figure.facecolor"] = "white"
  plt.rcParams["axes.facecolor"] = "#FAFCFE"
  plt.rcParams["axes.edgecolor"] = "#CBD5E1"
  plt.rcParams["axes.labelcolor"] = TEXT_COLOR
  plt.rcParams["xtick.color"] = TEXT_COLOR
  plt.rcParams["ytick.color"] = TEXT_COLOR
  plt.rcParams["text.color"] = TEXT_COLOR

def load_trunc_stats(dataset_dir, splits):
  sources = (
    ("copygen", None),
    ("codex", "codex"),
    ("claude", "claude"),
    ("chatgpt", "chatgpt"),
    ("dspark", "dspark"),
  )
  by_dom = defaultdict(lambda: {"n": 0, "cut_on": 0, "cut_off": 0})
  for folder, fixed_dom in sources:
    for split in splits:
      path = dataset_dir / folder / f"{split}.jsonl"
      if not path.is_file():
        continue
      with path.open(encoding="utf-8") as stream:
        for line in stream:
          if not line.strip():
            continue
          row = json.loads(line)
          dom = row["domain"] if fixed_dom is None else fixed_dom
          o_ids = row["output_ids"]
          trunc = not (o_ids and o_ids[-1] == EOS_ID)
          s = by_dom[dom]
          s["n"] += 1
          if trunc:
            if row.get("thinking", False):
              s["cut_on"] += 1
            else:
              s["cut_off"] += 1

  res = {d: dict(by_dom[d]) for d in DOMAINS}
  res["Overall"] = {
    "n": sum(res[d]["n"] for d in DOMAINS),
    "cut_on": sum(res[d]["cut_on"] for d in DOMAINS),
    "cut_off": sum(res[d]["cut_off"] for d in DOMAINS),
  }
  return res

def plot_cut(stats, out_path):
  fig, ax = plt.subplots(figsize=(13.2, 5.6))
  xs = list(range(len(LABELS)))
  w = 0.52

  cut_on = [stats[d]["cut_on"] for d in LABELS]
  cut_off = [stats[d]["cut_off"] for d in LABELS]
  totals = [a + b for a, b in zip(cut_on, cut_off)]
  ymax = max(10, max(totals) + 2)

  ax.bar(xs, cut_on, w, color=BLUE_DARK, edgecolor=EDGE_COLOR, linewidth=0.9)
  ax.bar(
    xs, cut_off, w, bottom=cut_on, color=GREEN_DARK,
    edgecolor=EDGE_COLOR, linewidth=0.9,
  )

  for x, d, tot in zip(xs, LABELS, totals):
    n = stats[d]["n"]
    pct = tot / max(1, n) * 100.0
    label = f"{tot} 条\n({pct:.2f}%)" if tot > 0 else "0 条\n(0.00%)"
    color = "#3A6387" if tot > 0 else "#94A3B8"
    ax.text(
      x, tot + 0.18, label, ha="center", va="bottom",
      fontsize=8.6, fontweight="bold" if tot > 0 else "normal", color=color,
    )

  ax.axvline(len(DOMAINS) - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.2)
  xlabels = [f"{DISPLAY_NAMES[d]}\n(n={stats[d]['n']})" for d in LABELS]
  ax.set_xticks(xs)
  ax.set_xticklabels(xlabels, fontsize=9.4)
  ax.set_ylim(0, ymax)
  ax.set_yticks(range(0, ymax + 1, 2))
  ax.set_ylabel("截断样本数（条）", fontsize=11, fontweight="bold")
  ax.set_title(
    "各子域数据截断统计（prompt <= 8192，max_len <= 16384）",
    fontsize=13, fontweight="bold", pad=14,
  )
  ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR)
  ax.set_axisbelow(True)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)

  ov = stats["Overall"]
  ov_cut = ov["cut_on"] + ov["cut_off"]
  ov_pct = ov_cut / max(1, ov["n"]) * 100.0
  note = (
    f"总截断：{ov_cut} / {ov['n']} 条（{ov_pct:.2f}%）\n"
    f"开启 CoT：{ov['cut_on']} 条 | 关闭 CoT：{ov['cut_off']} 条"
  )
  ax.text(
    0.015, 0.94, note, transform=ax.transAxes,
    ha="left", va="top", fontsize=9.2, color=TEXT_COLOR,
    bbox=dict(
      boxstyle="round,pad=0.45", facecolor="white", edgecolor="#CBD5E1",
      linewidth=0.9,
    ),
  )

  handles = [
    Patch(facecolor=BLUE_DARK, label="开启 CoT 截断数"),
    Patch(facecolor=GREEN_DARK, label="关闭 CoT 截断数"),
  ]
  ax.legend(
    handles=handles, loc="upper right", ncol=2, frameon=True,
    facecolor="white", edgecolor="#E2E8F0", fontsize=9.2,
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=300)
  plt.close(fig)

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
  parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
  parser.add_argument("--splits", nargs="+", default=list(SPLITS))
  args = parser.parse_args()

  setup_style()
  stats = load_trunc_stats(args.dataset_dir, args.splits)
  args.out_dir.mkdir(parents=True, exist_ok=True)
  out_path = args.out_dir / "dataset_cut.png"
  plot_cut(stats, out_path)

  print(f"{'domain':18s} | {'n':5s} | {'cut':4s} | {'pct':6s} | {'on/off':6s}")
  for d in LABELS:
    s = stats[d]
    tot = s["cut_on"] + s["cut_off"]
    pct = tot / max(1, s["n"]) * 100.0
    print(
      f"{DISPLAY_NAMES[d]:18s} | {s['n']:5d} | {tot:4d} | "
      f"{pct:5.2f}% | {s['cut_on']}/{s['cut_off']}",
    )
  print(f"\nSaved {out_path}", flush=True)

if __name__ == "__main__":
  main()

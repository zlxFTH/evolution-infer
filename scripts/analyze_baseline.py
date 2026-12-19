import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

GRID_COLOR = "#E2E8F0"
TEXT_COLOR = "#2D3748"
REF_COLOR = "#94A3B8"
COLORS = {
  "base": "#9FB6CD",
  "vllm": "#63B8FF",
  "evo_infer": "#74C991",
  "hf": "#94A3B8",
}

DISPLAY_NAMES = {
  "bench_vllm_ar": "AR",
  "bench_evo_infer_ar": "AR",
  "bench_vllm_ar_ngram5": "N-gram 5",
  "bench_vllm_ar_ngram3_5": "N-gram 3-5",
  "bench_vllm_ar_suffix": "Suffix",
  "bench_hf_ar": "HF\nAR",
  "bench_evo_infer_copygen": "CopyGen",
  "bench_evo_infer_copy_locator_sft": "CopyLocator\n(Pre-RL)",
  "bench_evo_infer_copy_locator": "CopyLocator\n(RL)",
  "bench_evo_infer_copy_locator_dspark": "CopyLocator\n+ DSpark",
  "bench_evo_infer_dspark": "DSpark",
  "bench_evo_infer_mix": "Mix",
}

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

def _backend_key(stem, baseline_stem):
  if stem == baseline_stem:
    return "base"
  if "evo_infer" in stem:
    return "evo_infer"
  if "hf" in stem:
    return "hf"
  return "vllm"

def _display_name(stem):
  if stem in DISPLAY_NAMES:
    return DISPLAY_NAMES[stem]
  return stem.removeprefix("bench_").replace("_", " ")

def load_benchmarks(results_dir):
  items = {}
  for path in sorted(results_dir.glob("bench_*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results")
    if isinstance(results, dict):
      items[path.name] = results
  return items

def plot_section(items, section, baseline_name, out_path):
  base_sec = items[baseline_name].get(section, {})
  base_overall = base_sec.get("Overall", {})
  base_tok_s = base_overall.get("output_tok_s")
  if not base_tok_s:
    raise ValueError(f"Missing Overall.output_tok_s in {baseline_name}")

  base_stem = Path(baseline_name).stem
  rows = []
  for fname, res in items.items():
    overall = res.get(section, {}).get("Overall", {})
    tok_s = overall.get("output_tok_s")
    if tok_s is None:
      continue
    stem = Path(fname).stem
    rows.append((
      tok_s / base_tok_s,
      tok_s,
      _display_name(stem),
      _backend_key(stem, base_stem),
    ))
  rows.sort(key=lambda x: x[0], reverse=True)

  speeds = [r[0] for r in rows]
  toks = [r[1] for r in rows]
  labels = [r[2] for r in rows]
  colors = [COLORS[r[3]] for r in rows]

  bar_w = 0.53
  fig_w = max(7.8, 0.78 * len(rows) + 1.4)
  fig, ax = plt.subplots(figsize=(fig_w, 3.05))
  x_pos = list(range(len(rows)))
  max_y = max(speeds)
  ax.set_xlim(-0.52, len(rows) - 0.48)
  ax.set_ylim(0, max_y * 1.24)
  ax.axhline(1.0, color=REF_COLOR, linestyle="--", linewidth=1.2, zorder=2)

  ax.bar(
    x_pos,
    speeds,
    width=bar_w,
    color=colors,
    edgecolor="white",
    linewidth=0.6,
    zorder=3,
  )

  for x, spd, tok_s in zip(x_pos, speeds, toks):
    ax.text(
      x,
      spd + max_y * 0.072,
      f"{spd:.2f}x",
      va="bottom",
      ha="center",
      fontsize=9.2,
      fontweight="bold",
      color=TEXT_COLOR,
    )
    ax.text(
      x,
      spd + max_y * 0.020,
      f"{tok_s:.1f} tok/s",
      va="bottom",
      ha="center",
      fontsize=7.6,
      color="#64748B",
      zorder=4,
      bbox={"facecolor": "#FAFCFE", "edgecolor": "none", "pad": 0.6},
    )

  ax.set_xticks(x_pos)
  ax.set_xticklabels(labels, fontsize=8.5, linespacing=1.05)
  ax.yaxis.set_major_locator(MultipleLocator(0.5))
  ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}x"))
  ax.grid(axis="y", color=GRID_COLOR, linestyle="-", linewidth=0.8, zorder=0)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)

  present = {r[3] for r in rows}
  legend_map = (
    ("base", "vLLM AR"),
    ("vllm", "vLLM Spec"),
    ("evo_infer", "Evo Infer"),
    ("hf", "HF Transformers"),
  )
  handles = [
    Patch(facecolor=COLORS[k], label=lbl)
    for k, lbl in legend_map if k in present
  ]
  if handles:
    ax.legend(
      handles=handles,
      loc="upper right",
      ncol=len(handles),
      frameon=True,
      facecolor="white",
      edgecolor="#CBD5E1",
      fontsize=8.6,
    )

  fig.tight_layout(pad=0.5)
  fig.text(
    0.5, -0.02,
    "注：Mix 在底层框架上有部分优化能同时作用于 CopyLocator / DSpark，"
    "但未进行重测，数据有偏差。",
    ha="center", va="top", fontsize=7.8, color="#64748B",
  )
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.08)
  plt.close(fig)

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
  parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
  parser.add_argument("--baseline", type=str, default="bench_vllm_ar.json")
  args = parser.parse_args()

  setup_style()
  items = load_benchmarks(args.results_dir)
  if args.baseline not in items:
    raise FileNotFoundError(f"Baseline not found: {args.baseline}")

  out_path = args.out_dir / "baseline_all.png"
  plot_section(items, "all", args.baseline, out_path)
  print(f"Saved {out_path}")

if __name__ == "__main__":
  main()

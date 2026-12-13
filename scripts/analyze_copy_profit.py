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
LEN_BUCKETS = (
  ("5-16", 5, 16),
  ("17-64", 17, 64),
  ("65-512", 65, 512),
  ("512+", 513, 10**9),
)

# Low-saturation cool palette (academic / eye-friendly)
BLUE_DARK = "#5B8DB8"
BLUE_LIGHT = "#B3CFE3"
GREEN_DARK = "#5E9E89"
GREEN_LIGHT = "#B4D9CC"
PURPLE_DARK = "#7D78A8"
PURPLE_LIGHT = "#C5C0DE"
BUCKET_COLORS = ("#8BB7C9", "#72A89C", "#6E87B5", "#8F82B3")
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

def load_records(dataset_dir, splits):
  sources = (
    ("copygen", None),
    ("codex", "codex"),
    ("claude", "claude"),
    ("chatgpt", "chatgpt"),
    ("dspark", "dspark"),
  )
  by_dom = defaultdict(list)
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
          c_len = len(row["cot_ids"])
          o_ids = row["output_ids"]
          o_len = len(o_ids) - (1 if o_ids and o_ids[-1] == EOS_ID else 0)
          gen_len = max(1, c_len + o_len)
          cot_spans = row.get("copy_cot", [])
          out_spans = row.get("copy_output", [])
          cot_cp = sum(e - s for _, s, e in cot_spans)
          out_cp = sum(e - s for _, s, e in out_spans)
          lens = [e - s for _, s, e in cot_spans + out_spans]
          by_dom[dom].append({
            "thinking": bool(row.get("thinking", False)),
            "gen": gen_len,
            "out_cp": out_cp,
            "cot_cp": cot_cp,
            "n_spans": len(lens),
            "lens": lens,
          })
  return by_dom

def filter_rows(rows, mode):
  if mode == "on":
    return [r for r in rows if r["thinking"]]
  if mode == "off":
    return [r for r in rows if not r["thinking"]]
  return rows

def summarize_rows(rows):
  n = len(rows)
  if n == 0:
    return {
      "n": 0, "avg_out": 0.0, "avg_cot": 0.0, "tok_out": 0.0, "tok_cot": 0.0,
      "trig_rate": 0.0, "avg_len": 0.0, "buckets": [0.0] * len(LEN_BUCKETS),
    }
  avg_out = sum(r["out_cp"] / r["gen"] for r in rows) / n * 100.0
  avg_cot = sum(r["cot_cp"] / r["gen"] for r in rows) / n * 100.0
  tot_gen = sum(r["gen"] for r in rows)
  tot_out_cp = sum(r["out_cp"] for r in rows)
  tot_cot_cp = sum(r["cot_cp"] for r in rows)
  tok_out = tot_out_cp / tot_gen * 100.0
  tok_cot = tot_cot_cp / tot_gen * 100.0

  tot_spans = sum(r["n_spans"] for r in rows)
  tot_cp = tot_out_cp + tot_cot_cp
  tot_dec = (tot_gen - tot_cp) + tot_spans
  trig_rate = tot_spans / max(1, tot_dec) * 100.0

  all_lens = [x for r in rows for x in r["lens"]]
  avg_len = tot_cp / len(all_lens) if all_lens else 0.0
  buckets = [
    sum(x for x in all_lens if lo <= x <= hi) / tot_cp * 100.0
    if tot_cp > 0 else 0.0
    for _, lo, hi in LEN_BUCKETS
  ]
  return {
    "n": n, "avg_out": avg_out, "avg_cot": avg_cot,
    "tok_out": tok_out, "tok_cot": tok_cot,
    "trig_rate": trig_rate, "avg_len": avg_len, "buckets": buckets,
  }

def build_metrics(by_dom, mode):
  res = {}
  pooled = []
  for dom in DOMAINS:
    rows = filter_rows(by_dom[dom], mode)
    res[dom] = summarize_rows(rows)
    pooled.extend(rows)
  # Sample-count weighted overall aggregation across all domains.
  res["Overall"] = summarize_rows(pooled)
  return res

def style_axes(ax, ylabel, title, ymax):
  ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
  ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
  ax.set_ylim(0, ymax)
  ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR)
  ax.set_axisbelow(True)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)

def plot_copy_profit(metrics, title, out_path, show_cot):
  fig, ax = plt.subplots(figsize=(12.8, 5.8))
  xs = list(range(len(LABELS)))
  w = 0.36

  avg_out = [metrics[d]["avg_out"] for d in LABELS]
  avg_cot = [metrics[d]["avg_cot"] for d in LABELS]
  tok_out = [metrics[d]["tok_out"] for d in LABELS]
  tok_cot = [metrics[d]["tok_cot"] for d in LABELS]

  xl = [x - w / 2 - 0.02 for x in xs]
  xr = [x + w / 2 + 0.02 for x in xs]

  ax.bar(xl, avg_out, w, color=BLUE_DARK, edgecolor=EDGE_COLOR, linewidth=0.8)
  ax.bar(
    xl, avg_cot, w, bottom=avg_out, color=BLUE_LIGHT,
    edgecolor=EDGE_COLOR, linewidth=0.8,
  )
  ax.bar(xr, tok_out, w, color=GREEN_DARK, edgecolor=EDGE_COLOR, linewidth=0.8)
  ax.bar(
    xr, tok_cot, w, bottom=tok_out, color=GREEN_LIGHT,
    edgecolor=EDGE_COLOR, linewidth=0.8,
  )

  for x, o, c in zip(xl, avg_out, avg_cot):
    tot = o + c
    ax.text(
      x, tot + 1.2, f"{tot:.1f}%", ha="center", va="bottom",
      fontsize=8.5, fontweight="bold", color="#3A6387",
    )
  for x, o, c in zip(xr, tok_out, tok_cot):
    tot = o + c
    ax.text(
      x, tot + 1.2, f"{tot:.1f}%", ha="center", va="bottom",
      fontsize=8.5, fontweight="bold", color="#3B7361",
    )

  ax.axvline(len(DOMAINS) - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.2)
  ax.set_xticks(xs)
  ax.set_xticklabels([DISPLAY_NAMES[d] for d in LABELS], fontsize=9.8)
  style_axes(ax, "Copy Token 占比（%）", title, 108)

  if show_cot:
    handles = [
      Patch(facecolor=BLUE_DARK, label="样本均值（Output 阶段 Copy）"),
      Patch(facecolor=BLUE_LIGHT, label="样本均值（CoT 阶段 Copy）"),
      Patch(facecolor=GREEN_DARK, label="Token 总量占比（Output 阶段 Copy）"),
      Patch(facecolor=GREEN_LIGHT, label="Token 总量占比（CoT 阶段 Copy）"),
    ]
    ncol = 2
  else:
    handles = [
      Patch(facecolor=BLUE_DARK, label="样本均值（Output 阶段 Copy）"),
      Patch(facecolor=GREEN_DARK, label="Token 总量占比（Output 阶段 Copy）"),
    ]
    ncol = 2
  ax.legend(
    handles=handles, loc="upper right", ncol=ncol, frameon=True,
    facecolor="white", edgecolor="#E2E8F0", fontsize=9,
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=300)
  plt.close(fig)

def plot_len_buckets(metrics, title, out_path):
  fig, ax = plt.subplots(figsize=(13.8, 5.8))
  xs = list(range(len(LABELS)))
  num_b = len(LEN_BUCKETS)
  w = 0.195
  offsets = [(i - (num_b - 1) / 2) * (w + 0.02) for i in range(num_b)]

  for i, (bname, _, _) in enumerate(LEN_BUCKETS):
    vals = [metrics[d]["buckets"][i] for d in LABELS]
    pos = [x + offsets[i] for x in xs]
    ax.bar(
      pos, vals, w, label=f"{bname} tokens",
      color=BUCKET_COLORS[i], edgecolor=EDGE_COLOR, linewidth=0.7,
    )
    for x, v in zip(pos, vals):
      if v >= 0.5:
        ax.text(
          x, v + 1.1, f"{v:.1f}%", ha="center", va="bottom",
          fontsize=7.3, color=TEXT_COLOR,
        )

  ax.axvline(len(DOMAINS) - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.2)
  xlabels = [
    f"{DISPLAY_NAMES[d]}\n(均值 {metrics[d]['avg_len']:.1f})" for d in LABELS
  ]
  ax.set_xticks(xs)
  ax.set_xticklabels(xlabels, fontsize=9.2)
  style_axes(ax, "各长度段 Copy Token 占比（%）", title, 105)
  ax.legend(
    title="单次 Copy 区间长度", loc="upper right", ncol=4, frameon=True,
    facecolor="white", edgecolor="#E2E8F0", fontsize=9, title_fontsize=9,
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=300)
  plt.close(fig)

def plot_copy_trigger(m_on, m_off, m_all, out_path):
  fig, (ax_top, ax_bot) = plt.subplots(
    2, 1, sharex=True, figsize=(13.8, 6.2),
    gridspec_kw={"height_ratios": [1.0, 3.6], "hspace": 0.08},
  )
  xs = list(range(len(LABELS)))
  w = 0.255
  series = (
    ("开启 CoT", m_on, -w - 0.025, BLUE_DARK, "#3A6387"),
    ("关闭 CoT", m_off, 0.0, GREEN_DARK, "#3B7361"),
    ("全部汇总", m_all, w + 0.025, PURPLE_DARK, "#55507A"),
  )

  for label, met, off, color, c_txt in series:
    pos = [x + off for x in xs]
    vals = [met[d]["trig_rate"] for d in LABELS]
    ax_top.bar(
      pos, vals, w, label=label, color=color,
      edgecolor=EDGE_COLOR, linewidth=0.8,
    )
    ax_bot.bar(
      pos, vals, w, color=color, edgecolor=EDGE_COLOR, linewidth=0.8,
    )
    for x, v in zip(pos, vals):
      if v > 32.0:
        ax_top.text(
          x, v + 1.5, f"{v:.1f}%", ha="center", va="bottom",
          fontsize=8.0, fontweight="bold", color=c_txt,
        )
      else:
        ax_bot.text(
          x, v + 0.55, f"{v:.1f}%", ha="center", va="bottom",
          fontsize=7.8, fontweight="bold", color=c_txt,
        )

  ax_top.set_ylim(85, 110)
  ax_bot.set_ylim(0, 32)
  for ax in (ax_top, ax_bot):
    ax.axvline(
      len(DOMAINS) - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.2,
    )
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

  ax_top.spines["bottom"].set_visible(False)
  ax_top.tick_params(bottom=False, labelbottom=False)
  ax_top.set_yticks([90, 100])
  ax_bot.set_yticks([0, 5, 10, 15, 20, 25, 30])

  # Draw subtle diagonal break marks on the y-axis spine.
  d_kw = dict(color="#94A3B8", clip_on=False, linewidth=1.1)
  ax_top.plot((-0.008, 0.008), (-0.06, 0.06), transform=ax_top.transAxes,
              **d_kw)
  ax_bot.plot((-0.008, 0.008), (0.985, 1.015), transform=ax_bot.transAxes,
              **d_kw)

  ax_bot.set_xticks(xs)
  ax_bot.set_xticklabels([DISPLAY_NAMES[d] for d in LABELS], fontsize=9.8)
  fig.supylabel("决策位置 Copy 触发率（%）", fontsize=11, fontweight="bold")
  ax_top.set_title(
    "各子域决策位置 Copy 触发率对比（min_copy = 5，Overall 按样本数加权）",
    fontsize=13, fontweight="bold", pad=12,
  )

  formula = (
    "触发率 = Copy 区间数 / 决策位置数\n"
    "决策位置数 = 总生成 Token − Copy Token + Copy 区间数"
  )
  ax_top.text(
    0.992, 0.88, formula, transform=ax_top.transAxes,
    ha="right", va="top", fontsize=8.8, color=TEXT_COLOR,
    bbox=dict(
      boxstyle="round,pad=0.45", facecolor="white", edgecolor="#CBD5E1",
      linewidth=0.9,
    ),
  )
  ax_bot.legend(
    handles=[
      Patch(facecolor=BLUE_DARK, label="开启 CoT"),
      Patch(facecolor=GREEN_DARK, label="关闭 CoT"),
      Patch(facecolor=PURPLE_DARK, label="全部汇总"),
    ],
    loc="upper right", ncol=3, frameon=True,
    facecolor="white", edgecolor="#E2E8F0", fontsize=9.2,
  )
  fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.09)
  fig.savefig(out_path, dpi=300)
  plt.close(fig)

def print_table(name, metrics):
  print(f"\n=== {name} ===")
  hdr = (
    f"{'domain':11s} | {'n':4s} | {'样本均值':6s} {'(Out/CoT)':11s} | "
    f"{'Token占比':7s} {'(Out/CoT)':11s} | {'avgL':5s} | "
    f"{'5-16/17-64/65-512/512+':23s} | {'触发率':6s}"
  )
  print(hdr)
  for d in LABELS:
    m = metrics[d]
    avg = m["avg_out"] + m["avg_cot"]
    tok = m["tok_out"] + m["tok_cot"]
    b = "/".join(f"{x:4.1f}" for x in m["buckets"])
    print(
      f"{d:11s} | {m['n']:4d} | {avg:5.1f}% "
      f"({m['avg_out']:4.1f}/{m['avg_cot']:4.1f}) | "
      f"{tok:5.1f}% ({m['tok_out']:4.1f}/{m['tok_cot']:4.1f}) | "
      f"{m['avg_len']:5.1f} | {b:23s} | {m['trig_rate']:5.2f}%",
    )

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
  parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
  parser.add_argument("--splits", nargs="+", default=list(SPLITS))
  args = parser.parse_args()

  setup_style()
  by_dom = load_records(args.dataset_dir, args.splits)
  m_on = build_metrics(by_dom, "on")
  m_off = build_metrics(by_dom, "off")
  m_all = build_metrics(by_dom, "all")

  args.out_dir.mkdir(parents=True, exist_ok=True)
  plot_copy_profit(
    m_on,
    "Copy Token 收益占比 —— 开启 CoT（min_copy = 5，Overall 按样本数加权）",
    args.out_dir / "copy_profit_cot_on.png",
    show_cot=True,
  )
  plot_copy_profit(
    m_off,
    "Copy Token 收益占比 —— 关闭 CoT（min_copy = 5，Overall 按样本数加权）",
    args.out_dir / "copy_profit_cot_off.png",
    show_cot=False,
  )
  plot_copy_profit(
    m_all,
    "Copy Token 收益占比 —— 全部汇总（min_copy = 5，Overall 按样本数加权）",
    args.out_dir / "copy_profit_all.png",
    show_cot=True,
  )
  plot_len_buckets(
    m_on,
    "Copy 区间长度分段 Token 占比 —— 开启 CoT（min_copy = 5，Overall 按样本数加权）",
    args.out_dir / "copy_profit_avg_len_cot_on.png",
  )
  plot_len_buckets(
    m_off,
    "Copy 区间长度分段 Token 占比 —— 关闭 CoT（min_copy = 5，Overall 按样本数加权）",
    args.out_dir / "copy_profit_avg_len_cot_off.png",
  )
  plot_copy_trigger(
    m_on, m_off, m_all,
    args.out_dir / "copy_profit_copy_ratio.png",
  )

  print_table("CoT ON", m_on)
  print_table("CoT OFF", m_off)
  print_table("ALL", m_all)
  print(f"\nSaved 6 charts to {args.out_dir}", flush=True)

if __name__ == "__main__":
  main()

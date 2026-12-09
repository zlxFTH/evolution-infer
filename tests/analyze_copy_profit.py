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
    "Noto Sans CJK",
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "PingFang SC",
    "Hiragino Sans GB",
    "Heiti SC",
    "SimHei",
    "Arial Unicode MS",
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
          p_len = len(row["prompt_ids"])
          c_len = len(row["cot_ids"])
          o_ids = row["output_ids"]
          o_len = len(o_ids) - (1 if o_ids and o_ids[-1] == EOS_ID else 0)
          gen_len = max(1, c_len + o_len)
          spans = row.get("copy_cot", []) + row.get("copy_output", [])
          p_cp = sum(e - s for _, s, e in spans if e <= p_len)
          s_cp = sum(e - s for _, s, e in spans if s >= p_len)
          lens = [e - s for _, s, e in spans]
          by_dom[dom].append({
            "thinking": bool(row.get("thinking", False)),
            "gen": gen_len,
            "p_cp": p_cp,
            "s_cp": s_cp,
            "lens": lens,
          })
  return by_dom

def filter_rows(rows, mode):
  if mode == "on":
    return [r for r in rows if r["thinking"]]
  if mode == "off":
    return [r for r in rows if not r["thinking"]]
  return rows

def summarize_domain(rows):
  n = len(rows)
  if n == 0:
    return {
      "n": 0, "mac_p": 0.0, "mac_s": 0.0, "mic_p": 0.0, "mic_s": 0.0,
      "trig_hi": 0.0, "trig_lo": 0.0, "avg_len": 0.0,
      "buckets": [0.0] * len(LEN_BUCKETS),
    }
  mac_p = sum(r["p_cp"] / r["gen"] for r in rows) / n * 100.0
  mac_s = sum(r["s_cp"] / r["gen"] for r in rows) / n * 100.0
  tot_gen = sum(r["gen"] for r in rows)
  mic_p = sum(r["p_cp"] for r in rows) / tot_gen * 100.0
  mic_s = sum(r["s_cp"] for r in rows) / tot_gen * 100.0

  ratios = [(r["p_cp"] + r["s_cp"]) / r["gen"] for r in rows]
  trig_hi = sum(x >= 0.10 for x in ratios) / n * 100.0
  trig_lo = sum(0.0 < x < 0.10 for x in ratios) / n * 100.0

  all_lens = [x for r in rows for x in r["lens"]]
  tot_cp = sum(all_lens)
  avg_len = tot_cp / len(all_lens) if all_lens else 0.0
  buckets = [
    sum(x for x in all_lens if lo <= x <= hi) / tot_cp * 100.0
    if tot_cp > 0 else 0.0
    for _, lo, hi in LEN_BUCKETS
  ]
  return {
    "n": n, "mac_p": mac_p, "mac_s": mac_s, "mic_p": mic_p, "mic_s": mic_s,
    "trig_hi": trig_hi, "trig_lo": trig_lo, "avg_len": avg_len,
    "buckets": buckets,
  }

def build_metrics(by_dom, mode):
  res = {}
  for dom in DOMAINS:
    res[dom] = summarize_domain(filter_rows(by_dom[dom], mode))
  # Equal-weight macro average across the 7 domains for Overall.
  k = len(DOMAINS)
  overall = {"n": sum(res[d]["n"] for d in DOMAINS)}
  for key in ("mac_p", "mac_s", "mic_p", "mic_s", "trig_hi", "trig_lo",
              "avg_len"):
    overall[key] = sum(res[d][key] for d in DOMAINS) / k
  overall["buckets"] = [
    sum(res[d]["buckets"][i] for d in DOMAINS) / k
    for i in range(len(LEN_BUCKETS))
  ]
  res["Overall"] = overall
  return res

def style_axes(ax, ylabel, title, ymax):
  ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
  ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
  ax.set_ylim(0, ymax)
  ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR)
  ax.set_axisbelow(True)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)

def plot_copy_profit(metrics, title, out_path):
  fig, ax = plt.subplots(figsize=(12.5, 5.8))
  xs = list(range(len(LABELS)))
  w = 0.36

  mac_p = [metrics[d]["mac_p"] for d in LABELS]
  mac_s = [metrics[d]["mac_s"] for d in LABELS]
  mic_p = [metrics[d]["mic_p"] for d in LABELS]
  mic_s = [metrics[d]["mic_s"] for d in LABELS]

  xl = [x - w / 2 - 0.02 for x in xs]
  xr = [x + w / 2 + 0.02 for x in xs]

  ax.bar(xl, mac_p, w, color=BLUE_DARK, edgecolor=EDGE_COLOR, linewidth=0.8)
  ax.bar(
    xl, mac_s, w, bottom=mac_p, color=BLUE_LIGHT,
    edgecolor=EDGE_COLOR, linewidth=0.8,
  )
  ax.bar(xr, mic_p, w, color=GREEN_DARK, edgecolor=EDGE_COLOR, linewidth=0.8)
  ax.bar(
    xr, mic_s, w, bottom=mic_p, color=GREEN_LIGHT,
    edgecolor=EDGE_COLOR, linewidth=0.8,
  )

  for x, p, s in zip(xl, mac_p, mac_s):
    tot = p + s
    ax.text(
      x, tot + 1.2, f"{tot:.1f}%", ha="center", va="bottom",
      fontsize=8.5, fontweight="bold", color="#3A6387",
    )
  for x, p, s in zip(xr, mic_p, mic_s):
    tot = p + s
    ax.text(
      x, tot + 1.2, f"{tot:.1f}%", ha="center", va="bottom",
      fontsize=8.5, fontweight="bold", color="#3B7361",
    )

  ax.axvline(len(DOMAINS) - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.2)
  ax.set_xticks(xs)
  ax.set_xticklabels(LABELS, fontsize=10.5)
  style_axes(ax, "Copy Token 占比（%）", title, 108)

  handles = [
    Patch(facecolor=BLUE_DARK, label="样本均值 Macro（来自 Prompt）"),
    Patch(facecolor=BLUE_LIGHT, label="样本均值 Macro（来自 CoT / 自生成）"),
    Patch(facecolor=GREEN_DARK, label="Token 总量占比 Micro（来自 Prompt）"),
    Patch(facecolor=GREEN_LIGHT, label="Token 总量占比 Micro（来自 CoT / 自生成）"),
  ]
  ax.legend(
    handles=handles, loc="upper right", ncol=2, frameon=True,
    facecolor="white", edgecolor="#E2E8F0", fontsize=9,
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=300)
  plt.close(fig)

def plot_len_buckets(metrics, title, out_path):
  fig, ax = plt.subplots(figsize=(13.0, 5.8))
  xs = list(range(len(LABELS)))
  n_b = len(LEN_BUCKETS)
  w = 0.19
  offsets = [(i - (n_b - 1) / 2) * (w + 0.015) for i in range(n_b)]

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
          fontsize=7.5, color=TEXT_COLOR,
        )

  ax.axvline(len(DOMAINS) - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.2)
  xlabels = [
    f"{d}\n(均值 {metrics[d]['avg_len']:.1f})" for d in LABELS
  ]
  ax.set_xticks(xs)
  ax.set_xticklabels(xlabels, fontsize=9.5)
  style_axes(ax, "各长度段 Copy Token 占比（%）", title, 105)
  ax.legend(
    title="单次 Copy 区间长度", loc="upper right", ncol=4, frameon=True,
    facecolor="white", edgecolor="#E2E8F0", fontsize=9, title_fontsize=9,
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=300)
  plt.close(fig)

def plot_copy_trigger(m_on, m_off, m_all, out_path):
  fig, ax = plt.subplots(figsize=(13.0, 5.8))
  xs = list(range(len(LABELS)))
  w = 0.25
  series = (
    ("开启 CoT", m_on, -w - 0.02, BLUE_DARK, BLUE_LIGHT, "#3A6387"),
    ("关闭 CoT", m_off, 0.0, GREEN_DARK, GREEN_LIGHT, "#3B7361"),
    ("全部汇总", m_all, w + 0.02, PURPLE_DARK, PURPLE_LIGHT, "#55507A"),
  )

  for _, met, off, c_hi, c_lo, c_txt in series:
    pos = [x + off for x in xs]
    hi = [met[d]["trig_hi"] for d in LABELS]
    lo = [met[d]["trig_lo"] for d in LABELS]
    ax.bar(pos, hi, w, color=c_hi, edgecolor=EDGE_COLOR, linewidth=0.8)
    ax.bar(
      pos, lo, w, bottom=hi, color=c_lo, edgecolor=EDGE_COLOR, linewidth=0.8,
    )
    for x, v_hi, v_lo in zip(pos, hi, lo):
      tot = v_hi + v_lo
      ax.text(
        x, tot + 1.0, f"{tot:.1f}%", ha="center", va="bottom",
        fontsize=7.8, fontweight="bold", color=c_txt,
      )
      if v_hi >= 16.0:
        ax.text(
          x, v_hi / 2.0, f"{v_hi:.0f}%", ha="center", va="center",
          fontsize=7.5, fontweight="bold", color="white",
        )

  ax.axvline(len(DOMAINS) - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.2)
  ax.set_xticks(xs)
  ax.set_xticklabels(LABELS, fontsize=10.5)
  style_axes(
    ax, "触发 Copy 样本占比（%）",
    "各子域 Copy 触发率对比（min_copy = 5，柱顶：>0%，深色内：>=10%）", 112,
  )
  handles = [
    Patch(facecolor=BLUE_DARK, label="开启 CoT（copy >= 10%）"),
    Patch(facecolor=BLUE_LIGHT, label="开启 CoT（0% < copy < 10%）"),
    Patch(facecolor=GREEN_DARK, label="关闭 CoT（copy >= 10%）"),
    Patch(facecolor=GREEN_LIGHT, label="关闭 CoT（0% < copy < 10%）"),
    Patch(facecolor=PURPLE_DARK, label="全部汇总（copy >= 10%）"),
    Patch(facecolor=PURPLE_LIGHT, label="全部汇总（0% < copy < 10%）"),
  ]
  ax.legend(
    handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.24),
    ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8,
  )
  fig.tight_layout()
  fig.savefig(out_path, dpi=300, bbox_inches="tight")
  plt.close(fig)

def print_table(name, metrics):
  print(f"\n=== {name} ===")
  hdr = (
    f"{'domain':11s} | {'n':4s} | {'macro%':6s} {'(P/S)':11s} | "
    f"{'micro%':6s} {'(P/S)':11s} | {'avgL':5s} | "
    f"{'5-16/17-64/65-512/512+':23s} | {'>0%':5s} {'>=10%':5s}"
  )
  print(hdr)
  for d in LABELS:
    m = metrics[d]
    mac = m["mac_p"] + m["mac_s"]
    mic = m["mic_p"] + m["mic_s"]
    b = "/".join(f"{x:4.1f}" for x in m["buckets"])
    tr = m["trig_hi"] + m["trig_lo"]
    print(
      f"{d:11s} | {m['n']:4d} | {mac:5.1f}% "
      f"({m['mac_p']:4.1f}/{m['mac_s']:4.1f}) | "
      f"{mic:5.1f}% ({m['mic_p']:4.1f}/{m['mic_s']:4.1f}) | "
      f"{m['avg_len']:5.1f} | {b:23s} | {tr:4.1f}% {m['trig_hi']:4.1f}%",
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
    "Copy Token 收益占比 —— 开启 CoT（min_copy = 5，Overall 为 7 域等权平均）",
    args.out_dir / "copy_profit_cot_on.png",
  )
  plot_copy_profit(
    m_off,
    "Copy Token 收益占比 —— 关闭 CoT（min_copy = 5，Overall 为 7 域等权平均）",
    args.out_dir / "copy_profit_cot_off.png",
  )
  plot_copy_profit(
    m_all,
    "Copy Token 收益占比 —— 全部汇总（min_copy = 5，Overall 为 7 域等权平均）",
    args.out_dir / "copy_profit_all.png",
  )
  plot_len_buckets(
    m_on,
    "Copy 区间长度分段 Token 占比 —— 开启 CoT（min_copy = 5，横轴附平均长度）",
    args.out_dir / "copy_profit_avg_len_cot_on.png",
  )
  plot_len_buckets(
    m_off,
    "Copy 区间长度分段 Token 占比 —— 关闭 CoT（min_copy = 5，横轴附平均长度）",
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

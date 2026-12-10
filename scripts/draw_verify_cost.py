import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT     = Path(__file__).resolve().parents[1]
IN_PATH  = ROOT / "results/verify_cost.json"
OUT_PATH = ROOT / "results/verify_cost_fit.png"

GRID_COLOR = "#E2E8F0"
TEXT_COLOR = "#2D3748"
PALETTE    = (
  "#64748B",
  "#5E9E89",
  "#5B8DB8",
  "#E07A5F",
  "#8E6BBF",
  "#C84B4B",
)
MARKERS = ("o", "s", "^", "D", "v", "P")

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

# Fritsch-Carlson 保形三次 Hermite 样条（过全部实测点且无过冲）
def _smooth_curve(xs, ys, steps=24):
  n = len(xs)
  if n < 3:
    return xs, ys
  h = [xs[i + 1] - xs[i] for i in range(n - 1)]
  d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
  m = [d[0]] + [0.0] * (n - 2) + [d[-1]]
  for i in range(1, n - 1):
    if d[i - 1] * d[i] > 0:
      w1 = 2 * h[i] + h[i - 1]
      w2 = h[i] + 2 * h[i - 1]
      m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

  sx, sy = [], []
  for i in range(n - 1):
    for j in range(steps):
      t   = j / steps
      t2  = t * t
      t3  = t2 * t
      h00 = 2 * t3 - 3 * t2 + 1
      h10 = t3 - 2 * t2 + t
      h01 = -2 * t3 + 3 * t2
      h11 = t3 - t2
      sx.append(xs[i] + t * h[i])
      sy.append(
        h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1]
        + h11 * h[i] * m[i + 1],
      )
  sx.append(xs[-1])
  sy.append(ys[-1])
  return sx, sy

def _plot_mode(ax, rows, title):
  rows    = sorted(rows, key=lambda r: r["batch_size"])
  k_max   = max(p["k"] for r in rows for p in r["points"])
  xs_line = [1, k_max]

  for idx, r in enumerate(rows):
    color  = PALETTE[idx % len(PALETTE)]
    marker = MARKERS[idx % len(MARKERS)]
    ks     = [p["k"] for p in r["points"]]
    ys     = [p["norm_cost"] for p in r["points"]]
    c, r2  = r["cost_ratio"], r["r2"]
    b      = r["batch_size"]
    ys_fit = [1.0 + c * (k - 1) for k in xs_line]
    sx, sy = _smooth_curve(ks, ys)

    ax.plot(
      sx, sy, color=color, linewidth=1.9, alpha=0.92, zorder=4,
      label=f"并发 B={b:<2d}  c={c:.4f}（R²={r2:.3f}）",
    )
    ax.scatter(
      ks, ys, color=color, marker=marker, s=28, zorder=5,
      edgecolors="white", linewidths=0.5,
    )
    ax.plot(
      xs_line, ys_fit, color=color, linewidth=1.25, linestyle="--",
      alpha=0.58, zorder=3,
    )

  ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
  ax.set_xlabel("并行验证长度 K（tokens / step）", fontsize=10.5, fontweight="bold")
  ax.set_ylabel("归一化单步耗时 T(B, K) / T(B, 1)", fontsize=10.5, fontweight="bold")
  ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.7, linestyle="--")
  ax.xaxis.grid(True, color=GRID_COLOR, linewidth=0.7, linestyle=":")
  ax.set_axisbelow(True)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  y_max = max(
    max(p["norm_cost"] for p in r["points"]) for r in rows
  )
  y_fit_max = max(1.0 + r["cost_ratio"] * (k_max - 1) for r in rows)
  y_top = max(y_max, y_fit_max)
  ax.set_xlim(0, k_max + 4)
  ax.set_ylim(0.85, y_top + 0.14 * (y_top - 0.85))
  ax.legend(
    loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
    fontsize=8.8,
  )

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--input", type=Path, default=IN_PATH)
  p.add_argument("--output", type=Path, default=OUT_PATH)
  p.add_argument("--ctx-len", type=int)
  args = p.parse_args()

  data    = json.loads(args.input.read_text(encoding="utf-8"))
  cfg     = data["config"]
  ctx_len = args.ctx_len if args.ctx_len is not None else cfg["ctx_lens"][0]
  rows    = [r for r in data["results"] if r["ctx_len"] == ctx_len]
  assert rows, f"no rows found for ctx_len={ctx_len}"

  all_rows = [r for r in rows if r["mode"] == "all_verify"]
  sgl_rows = [r for r in rows if r["mode"] == "single_verify"]

  setup_style()
  fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=300)
  _plot_mode(axes[0], all_rows, "全批同步验证（全部 B 条并发各验证 K 个 token）")
  _plot_mode(
    axes[1], sgl_rows, "单条触发验证（1 条验证 K 个，其余 B-1 条 decode 1 个）",
  )

  gpu = cfg["gpu"]
  fig.suptitle(
    f"投机验证边际开销线性拟合  T(B, K) / T(B, 1) ≈ 1 + c·(K - 1)"
    f"（{gpu}，ctx={ctx_len}）",
    fontsize=12.8, fontweight="bold", y=0.985,
  )
  fig.text(
    0.5, 0.935, "实线：实测平滑曲线  |  虚线：过 (1, 1) 最小二乘线性拟合",
    ha="center", va="center", fontsize=9.2, color="#64748B",
  )
  fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
  args.output.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.output, dpi=300)
  plt.close(fig)
  print(f"saved {args.output}", flush=True)

if __name__ == "__main__":
  main()

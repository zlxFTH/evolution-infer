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
ACCENT     = "#E07A5F"
BLUE_DARK  = "#5B8DB8"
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

def _style_axis(ax):
  ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.7, linestyle="--")
  ax.xaxis.grid(True, color=GRID_COLOR, linewidth=0.7, linestyle=":")
  ax.set_axisbelow(True)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)

def _plot_latency_fit(ax, rows):
  rows    = sorted(rows, key=lambda r: r["batch_size"])
  k_max   = max(p["k"] for r in rows for p in r["points"])
  xs_line = [1, k_max]

  for idx, r in enumerate(rows):
    color  = PALETTE[idx % len(PALETTE)]
    marker = MARKERS[idx % len(MARKERS)]
    ks     = [p["k"] for p in r["points"]]
    ys     = [p["norm_cost"] for p in r["points"]]
    c, b   = r["cost_ratio"], r["batch_size"]
    ys_fit = [1.0 + c * (k - 1) for k in xs_line]
    sx, sy = _smooth_curve(ks, ys)

    ax.plot(
      sx, sy, color=color, linewidth=1.9, alpha=0.92, zorder=4,
      label=f"并发 B={b:<2d}  斜率 c={c:.4f}",
    )
    ax.scatter(
      ks, ys, color=color, marker=marker, s=28, zorder=5,
      edgecolors="white", linewidths=0.5,
    )
    ax.plot(
      xs_line, ys_fit, color=color, linewidth=1.25, linestyle="--",
      alpha=0.58, zorder=3,
    )

  y_top = max(
    max(p["norm_cost"] for r in rows for p in r["points"]),
    max(1.0 + r["cost_ratio"] * (k_max - 1) for r in rows),
  )
  ax.set_title("归一化步耗时随验证长度 K 的变化", fontsize=11.5, fontweight="bold", pad=12)
  ax.set_xlabel("并行验证长度 K（tokens / step）", fontsize=10.5, fontweight="bold")
  ax.set_ylabel("归一化单步耗时 T(B, K) / T(B, 1)", fontsize=10.5, fontweight="bold")
  ax.set_xlim(0, k_max + 4)
  ax.set_ylim(0.85, y_top + 0.12 * (y_top - 0.85))
  _style_axis(ax)
  ax.legend(
    loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
    fontsize=9.0,
  )

def _plot_cost_vs_batch(ax, rows):
  rows = sorted(rows, key=lambda r: r["batch_size"])
  bs   = [r["batch_size"] for r in rows]
  cs   = [r["cost_ratio"] for r in rows]
  sx, sy = _smooth_curve(bs, cs)

  ax.plot(sx, sy, color=BLUE_DARK, linewidth=2.2, zorder=3)
  ax.fill_between(sx, 0, sy, color=BLUE_DARK, alpha=0.09, zorder=2)

  for b, c in zip(bs, cs):
    hi = b == 16
    ax.scatter(
      [b], [c], color=ACCENT if hi else BLUE_DARK,
      s=72 if hi else 42, zorder=5, edgecolors="white", linewidths=0.9,
    )
    dx, dy = (-4, 8) if b == 64 else ((-18, 10) if hi else (0, 8))
    ax.annotate(
      f"B={b}\nc={c:.4f}" if hi else f"{c:.4f}",
      xy=(b, c), xytext=(dx, dy), textcoords="offset points",
      ha="center", va="bottom",
      fontsize=9.0 if hi else 8.4,
      fontweight="bold" if hi else "normal",
      color=ACCENT if hi else TEXT_COLOR,
    )

  c_max = max(cs)
  ax.set_title(
    "单位 tok 验证成本 c(B) 随并发度 B 的变化",
    fontsize=11.5, fontweight="bold", pad=12,
  )
  ax.set_xlabel("并发度 B（batch size）", fontsize=10.5, fontweight="bold")
  ax.set_ylabel("拟合斜率 c（每多验 1 token 相对开销）", fontsize=10.5, fontweight="bold")
  ax.set_xticks(bs)
  ax.set_xlim(-2, max(bs) + 6)
  ax.set_ylim(0, c_max * 1.24)
  _style_axis(ax)

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--input", type=Path, default=IN_PATH)
  p.add_argument("--output", type=Path, default=OUT_PATH)
  p.add_argument("--ctx-len", type=int)
  args = p.parse_args()

  data    = json.loads(args.input.read_text(encoding="utf-8"))
  cfg     = data["config"]
  ctx_len = args.ctx_len if args.ctx_len is not None else cfg["ctx_lens"][0]
  rows    = [
    r for r in data["results"]
    if r["ctx_len"] == ctx_len and r["mode"] == "all_verify"
  ]
  assert rows, f"no all_verify rows found for ctx_len={ctx_len}"

  setup_style()
  fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=300)
  _plot_latency_fit(axes[0], rows)
  _plot_cost_vs_batch(axes[1], rows)

  gpu = cfg["gpu"]
  fig.suptitle(
    f"投机验证边际开销实测与线性拟合  T(B, K) / T(B, 1) ≈ 1 + c·(K - 1)"
    f"（{gpu}，ctx={ctx_len}）",
    fontsize=12.6, fontweight="bold", y=0.985,
  )
  fig.text(
    0.5, 0.932, "左图实线：实测平滑曲线  |  左图虚线：过 (1, 1) 线性拟合  |  右图高亮：16 并发工作点",
    ha="center", va="center", fontsize=9.1, color="#64748B",
  )
  fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.905))
  args.output.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.output, dpi=300)
  plt.close(fig)
  print(f"saved {args.output}", flush=True)

if __name__ == "__main__":
  main()

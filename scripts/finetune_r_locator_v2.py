from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from scripts.finetune_r_locator_v1 import run_finetune
from train.r_locator.train import r_forward_scores

def overrun_brake_loss(locator, x, labels, q):
  min_copy   = locator.params.spec.min_copy
  scan_chunk = locator.params.r_locator.scan_chunk
  total      = x.new_zeros((), dtype=torch.float32)

  for i, (t, l, r) in enumerate(labels):
    span = r - l
    if span < min_copy:
      continue
    end = min(r + min(span, scan_chunk), t)
    if end - l <= min_copy:
      continue
    s       = r_forward_scores(locator, x, l, end, q[i : i + 1])[min_copy :]
    cut     = span - min_copy
    targets = (torch.arange(s.numel(), device=s.device) >= cut).to(s.dtype)
    bce     = F.binary_cross_entropy_with_logits(s, targets, reduction="none")
    p       = s.detach().float().sigmoid()

    neg  = ((1.0 + p[: cut]) * bce[: cut]).sum()
    pos  = bce[cut] if r < t else 0.0
    over = (
      ((1.0 - p[cut + 1 :]) * bce[cut + 1 :]).mean()
      if cut + 1 < s.numel() else 0.0
    )
    total = total + neg + pos + over
  return total

def main():
  run_finetune(
    overrun_brake_loss,
    ROOT / "checkpoints/r_locator_ft_v2.pt",
    ROOT / "results/finetune_r_locator_v2_report.json",
    2,
  )

if __name__ == "__main__":
  main()

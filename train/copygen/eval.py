import math

import torch

@torch.no_grad()
def predict_item(heads, hidden, item):
  dev = hidden.device
  m   = torch.tensor(item["matched"], dtype=torch.long, device=dev)
  trig_logits, log_len = heads(hidden, m)
  probs = torch.softmax(trig_logits.float(), dim=-1)[:, 1].tolist()
  max_log = math.log(max(item["rem_lens"]))
  raw_l   = log_len.squeeze(-1).float().clamp(max=max_log).exp().floor().long()
  preds = raw_l.clamp_min(1).tolist()
  return probs, preds

def record_rollout(
  counts, item, probs, preds, th, min_match, min_copy, cost_ratio,
):
  matched    = item["matched"]
  first_lens = item["first_lens"]
  avails     = item["avails"]
  rem_lens   = item["rem_lens"]
  n, i       = len(matched), 0

  while i < n:
    if (
      matched[i] >= min_match and first_lens[i] > 0
      and probs[i] >= th and preds[i] >= min_copy
    ):
      k = min(preds[i], avails[i], rem_lens[i])
      if k >= min_copy:
        acc      = min(k, first_lens[i])
        replayed = int(acc < k)
        counts["tokens"]   += acc
        counts["cost"]     += 1.0 + cost_ratio * (k - 1) + replayed
        counts["proposes"] += 1
        counts["proposed"] += k
        counts["accepted"] += acc
        counts["replays"]  += replayed
        i += acc
        continue
    counts["tokens"] += 1
    counts["cost"]   += 1.0
    i += 1

def _record_length(c, actual, predicted):
  c["len_n"] += 1
  c["exact"] += int(predicted == actual)
  c["long"]  += int(predicted > actual)
  c["true"]  += actual
  c["acc"]   += min(predicted, actual)
  c["waste"] += max(predicted - actual, 0)
  c["miss"]  += max(actual - predicted, 0)

def record_heads(counts, item, probs, preds, th, min_match, min_copy):
  for m, bl, p, pl in zip(item["matched"], item["best_lens"], probs, preds):
    if m < min_match:
      continue
    is_pos = bl >= min_copy
    trig   = p >= th
    counts["m_n"]     += 1
    counts["num_pos"] += int(is_pos)
    counts["num_neg"] += int(not is_pos)
    counts["trig_n"]  += int(trig)
    counts["tp"]      += int(is_pos and trig)
    counts["fp"]      += int(not is_pos and trig)
    if is_pos:
      _record_length(counts, bl, pl)

def record_length_buckets(by_len, item, preds, min_match, min_copy, bucket_fn):
  for m, bl, pl in zip(item["matched"], item["best_lens"], preds):
    if m < min_match or bl < min_copy:
      continue
    _record_length(by_len[bucket_fn(bl)], bl, pl)

def summarize_copygen(c):
  cost     = max(c["cost"], 1e-6)
  proposes = max(c["proposes"], 1)
  num_pos  = max(c["num_pos"], 1)
  num_neg  = max(c["num_neg"], 1)
  trig_n   = max(c["trig_n"], 1)
  len_n    = max(c["len_n"], 1)
  out      = {
    "tokens":      int(c["tokens"]),
    "speedup":     c["tokens"] / cost,
    "proposes":    int(c["proposes"]),
    "accept_len":  c["accepted"] / proposes if c["proposes"] else 0.0,
    "propose_len": c["proposed"] / proposes if c["proposes"] else 0.0,
    "replay_rate": c["replays"] / proposes if c["proposes"] else 0.0,
    "m_n":         int(c["m_n"]),
    "num_pos":     int(c["num_pos"]),
    "tpr":         c["tp"] / num_pos,
    "fpr":         c["fp"] / num_neg,
    "prec":        c["tp"] / trig_n if c["trig_n"] else 0.0,
    "len_n":       int(c["len_n"]),
    "exact":       c["exact"] / len_n,
    "long":        c["long"] / len_n,
    "acc":         c["acc"] / len_n,
    "true":        c["true"] / len_n,
    "waste":       c["waste"] / len_n,
    "miss":        c["miss"] / len_n,
    "mae":         (c["waste"] + c["miss"]) / len_n,
  }
  if "rows" in c and c["rows"]:
    rows             = c["rows"]
    out["loss"]      = c["loss"] / rows
    out["trig_loss"] = c["trig_loss"] / rows
    out["len_loss"]  = c["len_loss"] / rows
  return out

def summarize_len_bucket(c, cost_ratio):
  n    = max(c["len_n"], 1)
  cost = n + cost_ratio * (c["acc"] + c["waste"] - n)
  return {
    "n":       int(c["len_n"]),
    "exact":   c["exact"] / n,
    "long":    c["long"] / n,
    "acc":     c["acc"] / n,
    "true":    c["true"] / n,
    "waste":   c["waste"] / n,
    "miss":    c["miss"] / n,
    "mae":     (c["waste"] + c["miss"]) / n,
    "speedup": c["acc"] / cost,
  }

def format_row(label, s):
  line = (
    f"{label:<18s} sp={s['speedup']:5.2f}x prop={s['proposes']:5d} "
    f"acc={s['accept_len']:4.1f}/{s['propose_len']:<4.1f} "
    f"rep={s['replay_rate']:.2f} tpr={s['tpr']:.3f} fpr={s['fpr']:.3f} "
    f"mae={s['mae']:4.1f}"
  )
  return f"{line} loss={s['loss']:.4f}" if "loss" in s else line

def format_len_row(label, s):
  return (
    f"{label:<10s} n={s['n']:5d} exact={s['exact']:.3f} "
    f"long={s['long']:.3f} acc={s['acc']:5.1f}/{s['true']:<5.1f} "
    f"waste={s['waste']:5.1f} miss={s['miss']:5.1f} "
    f"mae={s['mae']:5.1f} sp={s['speedup']:5.2f}x"
  )

import math

import torch
from torch import nn

FEATURE_DIM = 10

class CopyConfHead(nn.Module):
  def __init__(self, in_dim=FEATURE_DIM, hidden_dim=128):
    super().__init__()
    self.register_buffer("mean", torch.zeros(in_dim))
    self.register_buffer("std", torch.ones(in_dim))
    self.net = nn.Sequential(
      nn.Linear(in_dim, hidden_dim),
      nn.GELU(),
      nn.Linear(hidden_dim, hidden_dim),
      nn.GELU(),
      nn.Linear(hidden_dim, 1),
    )

  def fit_norm(self, feat):
    self.mean.copy_(feat.mean(dim=0))
    self.std.copy_(feat.std(dim=0).clamp_min(1e-6))

  def logits(self, feat):
    x = (feat - self.mean) / self.std
    return self.net(x).squeeze(-1)

  def forward(self, feat):
    return self.logits(feat).sigmoid()

  def predict_expected(self, feat, r_len, lcp, pre_lcp_sum):
    rem = (r_len - lcp).clamp_min(0.0)
    return pre_lcp_sum + self(feat) * rem

def common_prefix_len(a, b):
  lim = min(len(a), len(b))
  for i in range(lim):
    if a[i] != b[i]:
      return i
  return lim

def build_candidate_features(
  cand_rows, drafts, step_conf, pre_probs, logits, lse=None, max_l=None,
):
  dev = logits.device
  if not cand_rows:
    empty = torch.empty((0, FEATURE_DIM), dtype=torch.float32, device=dev)
    z = torch.empty(0, dtype=torch.float32, device=dev)
    return empty, z, z, z

  feats, r_lens, lcps, pre_lcps = [], [], [], []
  div_idx, div_r, div_k, div_tok = [], [], [], []
  for i, (row_idx, l_score, top1_score, copy_tokens) in enumerate(cand_rows):
    r_len = len(copy_tokens)
    d_row = drafts[row_idx]
    s_row = step_conf[row_idx]
    p_row = pre_probs[row_idx]
    lcp = common_prefix_len(copy_tokens, d_row)
    full_lcp = lcp >= min(len(d_row), r_len)
    e_ds = float(sum(p_row))
    pre_lcp_sum = float(sum(p_row[:lcp]))
    surv_before = 1.0 if lcp == 0 else float(p_row[lcp - 1])
    conf_div = 1.0 if full_lcp else float(s_row[lcp])
    if not full_lcp:
      div_idx.append(i)
      div_r.append(row_idx)
      div_k.append(lcp)
      div_tok.append(copy_tokens[lcp])
    feats.append([
      float(l_score),
      float(l_score - top1_score),
      math.log1p(r_len),
      float(lcp),
      1.0 if full_lcp else 0.0,
      e_ds,
      conf_div,
      surv_before,
      0.0,
      0.0,
    ])
    r_lens.append(float(r_len))
    lcps.append(float(lcp))
    pre_lcps.append(pre_lcp_sum)

  feat_t = torch.tensor(feats, dtype=torch.float32, device=dev)
  if div_idx:
    tok_t = torch.tensor(div_tok, dtype=torch.long, device=dev)
    if lse is None:
      uniq = list(dict.fromkeys(zip(div_r, div_k)))
      pos = {rk: j for j, rk in enumerate(uniq)}
      u_r = torch.tensor([r for r, _ in uniq], dtype=torch.long, device=dev)
      u_k = torch.tensor([k for _, k in uniq], dtype=torch.long, device=dev)
      inv = torch.tensor(
        [pos[rk] for rk in zip(div_r, div_k)], dtype=torch.long, device=dev,
      )
      rows = logits[u_r, u_k].float()
      lv = rows[inv, tok_t]
      lsev = rows.logsumexp(dim=-1)[inv]
      maxv = rows.max(dim=-1).values[inv]
    else:
      r_t = torch.tensor(div_r, dtype=torch.long, device=dev)
      k_t = torch.tensor(div_k, dtype=torch.long, device=dev)
      lv = logits[r_t, k_t, tok_t].float()
      lsev = lse[r_t, k_t].float()
      maxv = max_l[r_t, k_t].float()
    div_t = torch.tensor(div_idx, dtype=torch.long, device=dev)
    feat_t[div_t, 8] = lv - lsev
    feat_t[div_t, 9] = maxv - lv

  r_len_t = torch.tensor(r_lens, dtype=torch.float32, device=dev)
  lcp_t = torch.tensor(lcps, dtype=torch.float32, device=dev)
  pre_lcp_t = torch.tensor(pre_lcps, dtype=torch.float32, device=dev)
  return feat_t, r_len_t, lcp_t, pre_lcp_t

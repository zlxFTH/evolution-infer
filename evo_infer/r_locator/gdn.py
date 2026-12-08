import math

import torch
from torch import nn
import torch.nn.functional as F

from ..common.blocks import GDNBlock
from ..model.mlp import GatedMLP
from .encoder import MIN_COPY, FeatureEncoder, Anchors
from .hazard import (
  DEFAULT_MAX_SCAN, EARLY_STOP_EPS, MAX_TRAIN_LEN, SCAN_CHUNK,
  HazardRSession, chunk_survival, hazard_loss, hazard_predict,
  slice_source,
)

class GDNRLocator(FeatureEncoder):
  use_query_encoder = True
  anchor_batch_size = 16
  end_cost_ratio = 0.0023

  def __init__(
    self, d_model, d, min_copy, max_scan, max_train_len, scan_chunk,
    early_stop_eps, n_heads,
  ):
    super().__init__(d_model, d)
    assert d % n_heads == 0
    assert max_scan >= min_copy
    self.d = d
    self.n_heads = n_heads
    self.min_copy = min_copy
    self.max_scan = max_scan
    self.max_train_len = max_train_len
    self.scan_chunk = scan_chunk
    self.early_stop_eps = early_stop_eps
    self.query_encoder = FeatureEncoder(d_model, d)
    self.x_eos = nn.Parameter(torch.zeros(d))
    self.block = GDNBlock(d, n_heads)
    self.stop_head = GatedMLP(2 * d, d, 1)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def prepare_eval(self, x):
    return None

  def new_session(self, prompt_ids, max_new_tokens):
    return HazardRSession(self, prompt_ids, max_new_tokens)

  def forward_logits(self, x, visible, left, m, q):
    if not len(visible):
      return x.new_empty((0, 0))
    q = x[visible - 1] if q is None else q
    width = int(m.max().item())
    rows = []
    for i in range(len(visible)):
      steps = int(m[i])
      src = slice_source(x, visible[i], left[i], steps, self.x_eos)
      states = torch.cat((q[i].to(src.dtype)[None], src), dim=0)
      out, _, _ = self.block.forward_seq(states, None, None, True)
      feat = out[1:]
      q_exp = q[i].to(feat.dtype)[None].expand_as(feat)
      score = self.stop_head(torch.cat((feat, q_exp), dim=-1))
      rows.append(score.squeeze(-1))
    padded = (F.pad(r, (0, width + 1 - r.numel())) for r in rows)
    return torch.stack(list(padded))

  def loss(self, x, anchors, q):
    batch = Anchors(x, anchors)
    visible, left, right = batch.ends()
    if not len(left):
      return {"end": x.new_zeros(())}
    if q is not None and len(q) == len(batch.positive):
      if not batch.positive.all():
        q = q[batch.positive]
    m = (right - left).clamp_max(self.max_train_len)
    logits = self.forward_logits(x, visible, left, m, q)
    return {"end": hazard_loss(logits, visible, left, right, self.min_copy, m)}

  def predict_end(self, x, visible, left, cache, q, max_scan):
    if not len(visible):
      return x.new_empty((0,), dtype=torch.long)
    cap = self.max_scan if max_scan is None else max_scan
    m = (visible - left).clamp_max(cap)
    logits = self.forward_logits(x, visible, left, m, q)
    return hazard_predict(logits, left, m, self.min_copy, self.end_cost_ratio)

  @torch.no_grad()
  def locate(self, x, left, cache, q, max_scan):
    v = len(x)
    cap = self.max_scan if max_scan is None else max_scan
    m = min(v - left, cap)
    q_vec = x[v - 1 : v] if q is None else q.reshape(1, -1).to(x.dtype)
    src = slice_source(x, v, left, m, self.x_eos)
    logits, conv, recur, log_surv, start = [], None, None, 0.0, 0
    limit = math.log(self.early_stop_eps) if self.early_stop_eps > 0 else 0.0
    while start < len(src):
      end = min(start + self.scan_chunk, len(src))
      block = src[start:end]
      if start == 0:
        block = torch.cat((q_vec, block), dim=0)
      out, conv, recur = self.block.forward_seq(block, conv, recur, True)
      feat = out[1:] if start == 0 else out
      q_exp = q_vec.to(feat.dtype).expand_as(feat)
      scores = self.stop_head(torch.cat((feat, q_exp), dim=-1)).squeeze(-1)
      logits.append(scores[None])
      log_surv += chunk_survival(scores[None], start, self.min_copy)
      start = end
      if (start > self.min_copy and self.early_stop_eps > 0
          and log_surv < limit):
        break
    scanned = x.new_tensor([start - 1], dtype=torch.long)
    left_t = x.new_tensor([left], dtype=torch.long)
    return hazard_predict(
      torch.cat(logits, dim=1), left_t, scanned, self.min_copy,
      self.end_cost_ratio,
    ).item()

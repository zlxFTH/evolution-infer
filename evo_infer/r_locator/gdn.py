import math

import torch
from torch import nn
import torch.nn.functional as F

from ..common.blocks import GDNBlock
from ..common.encoder import Anchors, FeatureEncoder
from ..common.hazard import (
  HazardRSession, chunk_survival, hazard_loss, hazard_predict, slice_source,
)
from ..model.mlp import GatedMLP

class GDNRLocator(FeatureEncoder):
  use_query_encoder = True
  anchor_batch_size = 16
  end_cost_ratio = 0.0023

  def __init__(
    self, d_model, d, min_copy, max_train_len, scan_chunk, early_stop_eps,
    n_heads,
  ):
    super().__init__(d_model, d)
    assert d % n_heads == 0
    self.d = d
    self.n_heads = n_heads
    self.min_copy = min_copy
    self.max_train_len = max_train_len
    self.scan_chunk = scan_chunk
    self.early_stop_eps = early_stop_eps
    self.query_encoder = FeatureEncoder(d_model, d)
    self.x_eos = nn.Parameter(torch.zeros(d))
    self.block = GDNBlock(d, n_heads)
    self.stop_head = GatedMLP(2 * d, d, 1)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def new_session(self, prompt_ids, max_new_tokens):
    return HazardRSession(self, prompt_ids, max_new_tokens)

  def _score(self, feat, q_vec):
    q_exp = q_vec.to(feat.dtype).expand_as(feat)
    return self.stop_head(torch.cat((feat, q_exp), dim=-1)).squeeze(-1)

  def forward_logits(self, x, visible, left, m, q):
    if not len(visible):
      return x.new_empty((0, 0))
    q = x[visible - 1] if q is None else q
    width = int(m.max().item())
    rows = []
    for i in range(len(visible)):
      src = slice_source(x, visible[i], left[i], int(m[i]), self.x_eos)
      q_vec = q[i].to(src.dtype)[None]
      out, _, _ = self.block.forward_seq(
        torch.cat((q_vec, src), dim=0), None, None,
      )
      rows.append(self._score(out[1:], q_vec))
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

  @torch.no_grad()
  def predict_end(self, x, visible, left, q):
    if not len(visible):
      return x.new_empty((0,), dtype=torch.long)
    out = [
      self.locate(
        x[:int(visible[i])], int(left[i]), None if q is None else q[i],
      )
      for i in range(len(visible))
    ]
    return x.new_tensor(out, dtype=torch.long)

  @torch.no_grad()
  def locate(self, x, left, q):
    v = len(x)
    m = v - left
    if m < self.min_copy:
      return left
    q_vec = x[v - 1 : v] if q is None else q.reshape(1, -1).to(x.dtype)
    src = slice_source(x, v, left, m, self.x_eos)
    _, conv, recur = self.block.forward_seq(q_vec, None, None)
    chunks, log_surv, start = [], 0.0, 0
    eps = self.early_stop_eps
    limit = math.log(eps) if eps > 0 else -math.inf
    while start < len(src):
      end = min(start + self.scan_chunk, len(src))
      feat, conv, recur = self.block.forward_seq(src[start:end], conv, recur)
      scores = self._score(feat, q_vec)
      chunks.append(scores)
      log_surv += chunk_survival(scores, start, self.min_copy)
      start = end
      if start > self.min_copy and log_surv < limit:
        break
    logits = torch.cat(chunks)[None]
    scanned = x.new_tensor([start - 1], dtype=torch.long)
    left_t = x.new_tensor([left], dtype=torch.long)
    return hazard_predict(
      logits, left_t, scanned, self.min_copy, self.end_cost_ratio,
    ).item()

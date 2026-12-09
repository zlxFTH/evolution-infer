import math

import torch
from torch import nn
import torch.nn.functional as F

from ..utils.blocks import GDNBlock
from ..utils.encoder import Anchors, FeatureEncoder
from ..utils.hazard import (
  HazardRSession, chunk_survival, hazard_loss, hazard_predict,
)
from ..utils.slice_source import slice_source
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
    self.x_eos = nn.Parameter(torch.zeros(1, d))
    self.block = GDNBlock(d, n_heads)
    self.stop_head = GatedMLP(2 * d, d, 1)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def new_session(self, prompt_ids, max_new_tokens):
    return HazardRSession(self, prompt_ids, max_new_tokens)

  def _score(self, feat, q):
    return self.stop_head(
      torch.cat((feat, q.expand_as(feat)), dim=-1),
    ).squeeze(-1)

  def forward_logits(self, x, t, l, m, q):
    width = int(m.max().item())
    rows = []
    for i in range(len(t)):
      src = slice_source(x, t[i], l[i], int(m[i]), self.x_eos)
      q_i = q[i : i + 1]
      out, _, _ = self.block.forward_seq(
        torch.cat((q_i, src), dim=0), None, None,
      )
      rows.append(self._score(out[1:], q_i))
    padded = (F.pad(r, (0, width + 1 - r.numel())) for r in rows)
    return torch.stack(list(padded))

  def loss(self, x, anchors, q):
    batch = Anchors(x, anchors)
    t, l, right = batch.ends()
    if not len(l):
      return {"end": x.new_zeros(())}
    if len(q) == len(batch.positive) and not batch.positive.all():
      q = q[batch.positive]
    m = (right - l).clamp_max(self.max_train_len)
    logits = self.forward_logits(x, t, l, m, q)
    return {"end": hazard_loss(logits, t, l, right, self.min_copy, m)}

  @torch.no_grad()
  def locate(self, x, l, q):
    t = len(x)
    m = t - l
    if m < self.min_copy:
      return l
    src = slice_source(x, t, l, m, self.x_eos)
    _, conv, recur = self.block.forward_seq(q, None, None)
    chunks, log_surv, start = [], 0.0, 0
    eps = self.early_stop_eps
    limit = math.log(eps) if eps > 0 else -math.inf
    while start < len(src):
      end = min(start + self.scan_chunk, len(src))
      feat, conv, recur = self.block.forward_seq(src[start:end], conv, recur)
      scores = self._score(feat, q)
      chunks.append(scores)
      log_surv += chunk_survival(scores, start, self.min_copy)
      start = end
      if start > self.min_copy and log_surv < limit:
        break
    return hazard_predict(
      torch.cat(chunks), l, self.min_copy, self.end_cost_ratio,
    )

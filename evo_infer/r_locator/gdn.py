import math

import torch
from torch import nn
import torch.nn.functional as F

from ..model.mlp import GatedMLP
from ..utils.encoder import Anchors, FeatureEncoder
from ..utils.gdn_block import GDNBlock
from ..utils.hazard import HazardRSession, hazard_loss
from ..utils.slice_source import slice_source

class GDNRLocator(FeatureEncoder):
  use_query_encoder = True

  def __init__(self, params):
    m, s, r = params.model, params.spec, params.r_locator
    d = s.locator_dim
    super().__init__(m.hidden_size, d)
    assert d % r.n_heads == 0
    self.params = params
    self.min_copy = s.min_copy
    self.anchor_batch_size = r.anchor_batch_size
    self.query_encoder = FeatureEncoder(m.hidden_size, d)
    self.x_eos = nn.Parameter(torch.zeros(1, d))
    self.block = GDNBlock(d, r.n_heads)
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
    t, l, r = batch.ends()
    if not len(l):
      return {"end": x.new_zeros(())}
    if len(q) == len(batch.positive) and not batch.positive.all():
      q = q[batch.positive]
    m = r - l
    logits = self.forward_logits(x, t, l, m, q)
    return {"end": hazard_loss(logits, t, l, r, self.min_copy)}

  @torch.no_grad()
  def locate(self, x, l, q):
    t = len(x)
    m = t - l
    if m < self.min_copy:
      return l
    src = slice_source(x, t, l, m, self.x_eos)
    _, conv, recur = self.block.forward_seq(q, None, None)
    chunk = self.params.r_locator.scan_chunk
    log_surv, best_p, best_k, start = 0.0, -math.inf, self.min_copy, 0
    while start < len(src):
      end = min(start + chunk, len(src))
      feat, conv, recur = self.block.forward_seq(src[start:end], conv, recur)
      scores = self._score(feat, q).float()
      skip = max(0, self.min_copy - start)
      if skip < scores.numel():
        s = scores[skip:]
        cum = F.logsigmoid(-s).cumsum(0)
        enter = log_surv + F.pad(cum[:-1], (1, 0))
        log_p = enter + F.logsigmoid(s)
        if end == len(src):
          log_p[-1] = enter[-1]
        top_p, top_i = log_p.max(0)
        if top_p.item() > best_p:
          best_p = top_p.item()
          best_k = start + skip + top_i.item()
        log_surv += cum[-1].item()
      start = end
      if log_surv <= best_p:
        break
    return l + best_k

RLocator = GDNRLocator

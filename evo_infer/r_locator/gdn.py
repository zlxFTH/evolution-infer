import math

import torch
import torch.nn.functional as F

from ..model.mlp import GatedMLP
from ..utils.encoder import FeatureEncoder, Labels
from ..utils.gdn_block import GDNBlock
from ..utils.hazard import HazardRSession, hazard_loss

class RLocator(FeatureEncoder):
  def __init__(self, params):
    m, s, r = params.model, params.spec, params.r_locator
    d = s.locator_dim
    super().__init__(m.hidden_size, d)
    assert d % r.n_heads == 0
    self.params = params
    self.min_copy = s.min_copy
    self.label_batch_size = r.label_batch_size
    self.query_encoder = FeatureEncoder(m.hidden_size, d)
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

  def forward_logits(self, x, t, l, r, q):
    rows = []
    for i in range(len(t)):
      end = min(int(r[i]) + 1, int(t[i]))
      src = x[int(l[i]) : end]
      q_i = q[i : i + 1]
      out, _, _ = self.block.forward_seq(
        torch.cat((q_i, src), dim=0), None, None,
      )
      rows.append(self._score(out[1:], q_i))
    width = max(row.numel() for row in rows)
    padded = (F.pad(row, (0, width - row.numel())) for row in rows)
    return torch.stack(list(padded))

  # x: [T, d], labels: N 条 [(t, l, r)], q: (N, d)
  def loss(self, x, labels, q):
    b = Labels(x, labels)
    logits = self.forward_logits(x, b.t, b.l, b.r, q)
    return {"end": hazard_loss(logits, b.t, b.l, b.r, self.min_copy)}

  @torch.no_grad()
  def locate(self, x, l, q):
    t = len(x)
    if t - l < self.min_copy:
      return l
    src = x[l:t]
    _, conv, recur = self.block.forward_seq(q, None, None)
    cfg = self.params.r_locator
    thresh = math.log(cfg.stop_threshold / (1.0 - cfg.stop_threshold))
    start = 0
    while start < len(src):
      end = min(start + cfg.scan_chunk, len(src))
      feat, conv, recur = self.block.forward_seq(src[start:end], conv, recur)
      skip = max(0, self.min_copy - start)
      if skip < feat.size(0):
        hits = (self._score(feat[skip:], q) > thresh).nonzero()
        if hits.numel():
          return l + start + skip + hits[0].item()
      start = end
    return t

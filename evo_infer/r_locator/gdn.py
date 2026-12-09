import math

import torch
from torch import nn
import torch.nn.functional as F

from ..utils.mlp import GatedMLP
from ..utils.encoder import FeatureEncoder
from ..utils.gdn import GDN
from ..utils.hazard import HazardRSession

class RLocator(nn.Module):
  def __init__(self, params):
    super().__init__()

    s, r = params.spec, params.r_locator
    d = s.locator_dim

    assert d % r.n_heads == 0

    self.params        = params
    self.src_encoder   = FeatureEncoder(params, d)
    self.query_encoder = FeatureEncoder(params, d)
    self.gdn           = GDN(d, r.n_heads)
    self.stop_head     = GatedMLP(2 * d, d, 1)

  # hidden: 4 * list[(n, d_model)]
  def encode_src(self, hidden):
    return self.src_encoder(hidden)

  # hidden: 4 * list[(n, d_model)]
  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def new_session(self, prompt_ids, max_new_tokens):
    return HazardRSession(self, prompt_ids, max_new_tokens)

  def _score(self, feat, q):
    return self.stop_head(
      torch.cat((feat, q.expand_as(feat)), dim=-1),
    ).squeeze(-1)

  def forward_scores(self, x, l, end, q):
    out, _, _ = self.gdn.forward_seq(
      torch.cat((q, x[l : end]), dim=0), None, None,
    )
    return self._score(out[1 :], q)

  def loss(self, x, labels, q):
    min_copy = self.params.spec.min_copy
    total = x.new_zeros(())
    for i, (t, l, r) in enumerate(labels):
      end = min(r + 1, t)
      if end - l <= min_copy:
        continue
      scores = self.forward_scores(x, l, end, q[i : i + 1])
      s = scores[min_copy :]
      targets = torch.zeros_like(s)
      if r < t:
        targets[-1] = 1.0
      total = total + F.binary_cross_entropy_with_logits(
        s, targets, reduction="sum",
      )
    return {"end": total}

  @torch.no_grad()
  def locate(self, x, l, q):
    min_copy = self.params.spec.min_copy
    t = len(x)
    if t - l < min_copy:
      return l
    src = x[l:t]
    _, conv, recur = self.gdn.forward_seq(q, None, None)
    cfg = self.params.r_locator
    thresh = math.log(cfg.stop_threshold / (1.0 - cfg.stop_threshold))
    start = 0
    while start < len(src):
      end = min(start + cfg.scan_chunk, len(src))
      feat, conv, recur = self.gdn.forward_seq(src[start:end], conv, recur)
      skip = max(0, min_copy - start)
      if skip < feat.size(0):
        hits = (self._score(feat[skip:], q) > thresh).nonzero()
        if hits.numel():
          return l + start + skip + hits[0].item()
      start = end
    return t

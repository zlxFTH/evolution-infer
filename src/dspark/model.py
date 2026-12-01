import torch
import torch.nn.functional as F
from torch import Tensor, nn

from infer.decode.sampling import SamplingParams

from .backbone import ParallelBackbone
from .config import DSparkConfig
from .heads import ConfidenceHead, MarkovHead

class DSparkModel(nn.Module):
  """Draft from the last cached hidden states and the next (uncached) token."""

  def __init__(self, cfg: DSparkConfig):
    super().__init__()
    self.cfg = cfg
    self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.draft_dim)
    self.backbone = ParallelBackbone(cfg)
    self.markov = MarkovHead(cfg.draft_dim, cfg.markov_rank)
    self.conf_head = ConfidenceHead(cfg.draft_dim)
    self.to_target = nn.Linear(cfg.draft_dim, cfg.hidden_size, bias=False)

  def _logits(self, h, lm_head):
    if lm_head is None:
      # A tied vocabulary projection also supports standalone tests.
      return F.linear(h, self.tok_emb.weight)
    h = self.to_target(h)
    if isinstance(lm_head, nn.Linear):
      h = h.to(lm_head.weight.dtype)
    return lm_head(h)

  def forward_train(
    self, anchor_hiddens, anchor_tokens, target_tokens, lm_head=None,
  ) -> tuple[Tensor, Tensor]:
    prev_tokens = torch.cat((anchor_tokens[:, None], target_tokens[:, :-1]), 1)
    h = self.backbone(anchor_hiddens, self.tok_emb(anchor_tokens))
    prev_embs = self.tok_emb(prev_tokens)
    outputs, state = [], None
    for h_k, prev_emb in zip(h.unbind(1), prev_embs.unbind(1)):
      u, state = self.markov(h_k, prev_emb, state)
      outputs.append(u)
    return self._logits(torch.stack(outputs, 1), lm_head), self.conf_head(h)

  @torch.inference_mode()
  def draft(
    self, anchor_hiddens, anchor_tokens, samplings: list[SamplingParams],
    lm_head=None,
  ) -> tuple[list[list[int]], list[list[Tensor] | None], Tensor]:
    prev_emb = self.tok_emb(anchor_tokens)
    h = self.backbone(anchor_hiddens, prev_emb)
    probs = [[] if s.temperature > 0 else None for s in samplings]
    tokens, state = [], None
    for h_k in h.unbind(1):
      u, state = self.markov(h_k, prev_emb, state)
      logits = self._logits(u, lm_head)
      picks = logits.argmax(dim=-1)
      for i, (sampling, values) in enumerate(zip(samplings, probs)):
        if values is not None:
          q = sampling.probs(logits[i])
          values.append(q)
          picks[i:i + 1] = torch.multinomial(q, 1, generator=sampling.generator)
      tokens.append(picks)
      prev_emb = self.tok_emb(picks)
    # Scheduling must not depend on sampled draft tokens.
    return torch.stack(tokens, 1).tolist(), probs, self.conf_head(h)

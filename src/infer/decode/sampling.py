from dataclasses import dataclass

import torch

@dataclass(slots=True)
class SamplingParams:
  temperature: float = 0.0
  top_k: int = 0
  top_p: float = 1.0
  generator: torch.Generator | None = None

  def probs(self, logits_1d: torch.Tensor) -> torch.Tensor:
    """Return the vocabulary distribution used by sample()."""
    if self.temperature <= 0.0:
      return torch.zeros_like(logits_1d, dtype=torch.float32).scatter_(
        0, logits_1d.argmax().view(1), 1.0,
      )
    logits = logits_1d.float() / self.temperature
    if 0 < self.top_k < logits.numel():
      values, indices = logits.topk(self.top_k)
      logits = torch.full_like(logits, -torch.inf).scatter_(0, indices, values)
    if 0.0 < self.top_p < 1.0:
      values, indices = logits.sort(descending=True)
      probs = values.softmax(dim=-1)
      logits.scatter_(
        0, indices,
        values.masked_fill(
          probs.cumsum(dim=-1) - probs >= self.top_p, -torch.inf,
        ),
      )
    return logits.softmax(dim=-1)

  def sample(self, logits_1d: torch.Tensor) -> int:
    if self.temperature <= 0.0:
      return logits_1d.argmax().item()
    return torch.multinomial(
      self.probs(logits_1d), num_samples=1, generator=self.generator,
    ).item()

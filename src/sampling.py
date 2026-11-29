from dataclasses import dataclass

import torch

@dataclass(slots=True)
class SamplingParams:
  temperature: float = 0.0
  top_k: int = 0
  top_p: float = 1.0
  generator: torch.Generator | None = None

  def sample(self, logits_1d: torch.Tensor) -> int:
    if self.temperature <= 0.0:
      return logits_1d.argmax().item()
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
    return torch.multinomial(
      logits.softmax(dim=-1), num_samples=1, generator=self.generator,
    ).item()

import torch
import torch.nn.functional as F

class HazardRSession:
  def __init__(self, model, prompt_ids, max_new_tokens):
    self.model = model
    self.prompt_len = len(prompt_ids)
    self.t = 0
    self.last_q = None
    weight = model.src_encoder.out_norm.weight
    capacity = self.prompt_len + max_new_tokens
    self.x = weight.new_empty((capacity, weight.numel()))

  @torch.no_grad()
  def commit(self, ids, hidden):
    if not len(ids):
      return
    start = self.t
    end = start + len(ids)
    x = self.model.encode_src(hidden)
    q = self.model.encode_query([h[-1:] for h in hidden])
    self.x[start:end] = x
    self.t = end
    self.last_q = q

  @torch.no_grad()
  def locate(self, l):
    return self.model.locate(self.x[:self.t], l, self.last_q)

def chunk_survival(scores, start, min_copy):
  skip = max(0, min_copy - start)
  if skip >= scores.numel():
    return 0.0
  return F.logsigmoid(-scores[skip:].float()).sum().item()

import torch

def slice_source(x, t, l, m, x_eos):
  t, l = int(t), int(l)
  if l + m < t:
    return x[l : l + m + 1]
  return torch.cat((x[l:t], x_eos.to(x.dtype)))

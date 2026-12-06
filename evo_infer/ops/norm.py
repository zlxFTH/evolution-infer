import torch
import torch.nn.functional as F

def rms_norm(x, weight, eps):
  xx = x.float()
  rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + eps)
  return (xx * rms * (1.0 + weight.float())).to(x.dtype)

def rms_norm_gated(x, gate, weight, eps):
  xx = x.float()
  rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + eps)
  out = (xx * rms).to(x.dtype) * weight
  return (out * F.silu(gate.float())).to(x.dtype)

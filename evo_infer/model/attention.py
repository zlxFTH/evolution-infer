import torch
from torch import nn

from ..ops.attention import paged_attention, pytorch
from ..params import Model
from .norm import RMSNorm
from .rope import RoPE

class Attention(nn.Module):
  def __init__(self, layer_id, cfg=None):
    super().__init__()

    self.layer_id = layer_id
    self.cfg = cfg or Model()

    self.q_proj = nn.Linear(
      self.cfg.hidden_size, self.cfg.num_heads * self.cfg.head_dim * 2,
      bias=False,
    )
    self.k_proj = nn.Linear(
      self.cfg.hidden_size, self.cfg.num_kv_heads * self.cfg.head_dim,
      bias=False,
    )
    self.v_proj = nn.Linear(
      self.cfg.hidden_size, self.cfg.num_kv_heads * self.cfg.head_dim,
      bias=False,
    )
    self.o_proj = nn.Linear(
      self.cfg.num_heads * self.cfg.head_dim, self.cfg.hidden_size,
      bias=False,
    )

    self.q_norm = RMSNorm(self.cfg.head_dim, self.cfg.rms_norm_eps)
    self.k_norm = RMSNorm(self.cfg.head_dim, self.cfg.rms_norm_eps)
    self.rope = RoPE(self.cfg)

  def forward(
    self, positions, x,
    cache, *, batch_ctx=None,
  ):
    seq_len = x.shape[0]

    q, gate = torch.chunk(
      self.q_proj(x).view(
        seq_len, self.cfg.num_heads, self.cfg.head_dim * 2,
      ), 2, dim=-1,
    )
    gate = gate.reshape(seq_len, -1)
    k = self.k_proj(x).view(
      seq_len, self.cfg.num_kv_heads, self.cfg.head_dim,
    )
    v = self.v_proj(x).view(
      seq_len, self.cfg.num_kv_heads, self.cfg.head_dim,
    )

    q = self.q_norm(q)
    k = self.k_norm(k)
    q, k = self.rope(positions, q, k)

    if batch_ctx is not None:
      out = paged_attention(
        q, k, v, cache.k_cache[self.layer_id], cache.v_cache[self.layer_id],
        batch_ctx, backend=cache.params.runtime.attn_backend,
      )
    else:
      out = pytorch.attention(q, k, v, is_causal=True)
    return self.o_proj(out.reshape(seq_len, -1) * torch.sigmoid(gate))

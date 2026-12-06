import torch
from torch import nn
import torch.nn.functional as F

from ..ops.gdn import batch_causal_conv1d, batch_gated_delta
from ..ops.gdn import gated_delta_recur
from ..params import Model
from .norm import RMSNormGated

class LinearAttention(nn.Module):
  def __init__(self, layer_id, cfg=None):
    super().__init__()

    self.layer_id = layer_id
    self.cfg = cfg or Model()
    self.chunked_gdn = False

    self.in_proj_qkv = nn.Linear(
      self.cfg.hidden_size, self.cfg.conv_dim, bias=False,
    )
    self.in_proj_a = nn.Linear(
      self.cfg.hidden_size, self.cfg.linear_num_v_heads, bias=False,
    )
    self.in_proj_b = nn.Linear(
      self.cfg.hidden_size, self.cfg.linear_num_v_heads, bias=False,
    )
    self.in_proj_z = nn.Linear(
      self.cfg.hidden_size, self.cfg.v_dim, bias=False,
    )

    self.conv1d = nn.Conv1d(
      in_channels=self.cfg.conv_dim,
      out_channels=self.cfg.conv_dim,
      kernel_size=self.cfg.linear_num_kernel,
      groups=self.cfg.conv_dim,
      padding=self.cfg.linear_num_kernel - 1,
      bias=False,
    )

    self.dt_bias = nn.Parameter(torch.ones(self.cfg.linear_num_v_heads))
    self.A_log = nn.Parameter(torch.zeros(self.cfg.linear_num_v_heads))
    self.norm = RMSNormGated(
      self.cfg.linear_head_dim, self.cfg.rms_norm_eps,
    )
    self.out_proj = nn.Linear(
      self.cfg.v_dim, self.cfg.hidden_size, bias=False,
    )

  def forward(
    self, x, cache,
    *, batch_ctx=None,
  ):
    seq_len = x.shape[0]

    qkv = self.in_proj_qkv(x)
    z = self.in_proj_z(x).view(
      seq_len, self.cfg.linear_num_v_heads, self.cfg.linear_head_dim,
    )
    a = self.in_proj_a(x)
    b = self.in_proj_b(x)

    qkv_t = qkv.transpose(0, 1)
    if batch_ctx is not None:
      qkv = batch_causal_conv1d(
        qkv_t, self.conv1d.weight, cache.conv_state[self.layer_id],
        batch_ctx, cache.params.runtime.gdn_backend,
      )
    else:
      qkv = F.silu(self.conv1d(qkv_t)[:, : seq_len]).transpose(0, 1)

    q, k, v = torch.split(
      qkv, [self.cfg.qk_dim, self.cfg.qk_dim, self.cfg.v_dim], dim=-1,
    )
    q = q.reshape(seq_len, self.cfg.linear_num_kq_heads, -1)
    k = k.reshape(seq_len, self.cfg.linear_num_kq_heads, -1)
    v = v.reshape(seq_len, self.cfg.linear_num_v_heads, -1)

    # 原地复制，不是拼接
    repeat = self.cfg.linear_num_v_heads // self.cfg.linear_num_kq_heads
    q = q.repeat_interleave(repeat, dim=1)
    k = k.repeat_interleave(repeat, dim=1)

    # 下面全部用 float32
    q = (
      F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
      * (self.cfg.linear_head_dim ** -0.5)
    )
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    v = v.float()
    # Match Qwen3_5GatedDeltaNet: apply sigmoid before casting to FP32.
    beta = b.sigmoid().float()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

    if batch_ctx is not None:
      out = batch_gated_delta(
        q, k, v, g, beta, cache.recur_state[self.layer_id], batch_ctx,
        cache.params.runtime.gdn_backend, chunked=self.chunked_gdn,
      )
    else:
      state = torch.zeros(
        self.cfg.recur_shape, dtype=torch.float32, device=x.device,
      )
      out, state = gated_delta_recur(
        q, k, v, g, beta, state, chunked=self.chunked_gdn,
      )

    out = out.to(x.dtype)
    out = self.norm(
      out.reshape(-1, self.cfg.linear_head_dim),
      z.reshape(-1, self.cfg.linear_head_dim),
    )
    return self.out_proj(out.reshape(seq_len, -1))

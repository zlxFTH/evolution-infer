from collections import defaultdict

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from constant import *
from cache import Cache
from gdn import chunk_gated_delta

def _build_tree_mask(
  tree_parents: list[int], prefix_len: int, device,
) -> torch.Tensor:
  seq_len = len(tree_parents)
  mask = torch.ones(
    (seq_len, prefix_len + seq_len), dtype=torch.bool, device=device,
  )
  mask[:, prefix_len:] = False
  rows, cols = [], []
  for i in range(seq_len):
    cur = i
    while cur != -1:
      rows.append(i)
      cols.append(prefix_len + cur)
      cur = tree_parents[cur]
  row, col = torch.tensor([rows, cols], dtype=torch.long, device=device)
  mask[row, col] = True
  return mask

def _build_tree_conv_idx(
  tree_parents: list[int], k_len: int, device,
) -> torch.Tensor:
  windows = []
  for i in range(len(tree_parents)):
    nodes = []
    cur = i
    while cur != -1 and len(nodes) < k_len + 1:
      nodes.append(k_len + cur)
      cur = tree_parents[cur]
    missing = k_len + 1 - len(nodes)
    windows.append([*range(k_len - missing, k_len), *reversed(nodes)])
  return torch.tensor(windows, dtype=torch.long, device=device).reshape(
    -1, k_len + 1,
  )

class RMSNorm(nn.Module):
  def __init__(self, dim: int = hidden_size):
    super().__init__()

    self.eps = rms_norm_eps
    self.weight = nn.Parameter(torch.zeros(dim)) # 支持多维度

  def forward(self, x: torch.Tensor):
    xx = x.float()
    rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    return (xx * rms * (1.0 + self.weight.float())).to(x.dtype)

class MLP(nn.Module):
  def __init__(self):
    super().__init__()

    self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
    self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
    self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

  def forward(self, x: torch.Tensor):
    # SwiGLU: down(silu(gate(x)) * up(x))
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

def rotate_half(x: torch.Tensor):
  x1 = x[..., : x.shape[-1] // 2]
  x2 = x[..., x.shape[-1] // 2 :]
  return torch.cat((-x2, x1), dim=-1)

class RoPE(nn.Module): 
  def __init__(self):
    super().__init__()

    inv_freq = 1.0 / (base ** (
      torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim
    ))
    t = torch.arange(max_positions, dtype=torch.float32)
    freq = torch.outer(t, inv_freq)
    emb = torch.cat((freq, freq), dim=-1)

    # persistent=False 不存进权重文件
    self.register_buffer("cos_cached", emb.cos(), persistent=False)
    self.register_buffer("sin_cached", emb.sin(), persistent=False)

  # positions: [seq_len]
  # q: [seq_len, num_heads, head_dim]
  # k: [seq_len, num_kv_heads, head_dim]
  def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
    cos = self.cos_cached[positions].unsqueeze(1).to(q.dtype)
    sin = self.sin_cached[positions].unsqueeze(1).to(q.dtype)

    q_rot, q_pass = q[..., : rotary_dim], q[..., rotary_dim :]
    k_rot, k_pass = k[..., : rotary_dim], k[..., rotary_dim :]

    q_rot = q_rot * cos + rotate_half(q_rot) * sin
    k_rot = k_rot * cos + rotate_half(k_rot) * sin

    return (
      torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1),
    )

class Attention(nn.Module):
  def __init__(self, layer_id: int):
    super().__init__()

    self.layer_id = layer_id

    self.q_proj = nn.Linear(hidden_size, num_heads * head_dim * 2, bias=False)
    self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
    self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
    self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    self.q_norm = RMSNorm(head_dim)
    self.k_norm = RMSNorm(head_dim)
    self.rope = RoPE()

  def forward(
    self, positions: torch.Tensor, x: torch.Tensor, cache: Cache | None,
    *, tree_mask: torch.Tensor | None = None,
  ):
    seq_len = x.shape[0]

    q, gate = torch.chunk(
      self.q_proj(x).view(seq_len, num_heads, head_dim * 2), 2, dim=-1,
    )
    gate = gate.reshape(seq_len, -1)
    k = self.k_proj(x).view(seq_len, num_kv_heads, head_dim)
    v = self.v_proj(x).view(seq_len, num_kv_heads, head_dim)

    q = self.q_norm(q)
    k = self.k_norm(k)
    q, k = self.rope(positions, q, k)

    if cache is not None:
      if tree_mask is not None:
        k, v = cache.upd_kv_cache(self.layer_id, k, v, temporary=True)
      else:
        cache.upd_kv_cache(self.layer_id, k, v)
        end = cache.seq_len + seq_len
        k, v = (
          cache.k_cache[self.layer_id][: end],
          cache.v_cache[self.layer_id][: end],
        )

    q = torch.transpose(q, 0, 1).unsqueeze(0)
    k = torch.transpose(k, 0, 1).unsqueeze(0)
    v = torch.transpose(v, 0, 1).unsqueeze(0)

    mask = tree_mask
    is_causal = tree_mask is None and (cache is None or cache.is_prefill)
    if mask is None and not is_causal and seq_len > 1:
      mask = causal_lower_right(seq_len, k.size(-2))
    out = F.scaled_dot_product_attention(
      q, k, v, attn_mask=mask, is_causal=is_causal, enable_gqa=True,
    )

    out = out.squeeze(0).transpose(0, 1).reshape(seq_len, -1)
    out = out * torch.sigmoid(gate)
    return self.o_proj(out)

class RMSNormGated(nn.Module):
  def __init__(self, dim: int):
    super().__init__()

    self.eps = rms_norm_eps
    self.weight = nn.Parameter(torch.ones(dim))

  def forward(self, x: torch.Tensor, gate: torch.Tensor):
    xx = x.float()
    rms = torch.rsqrt(xx.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    out = (xx * rms).to(x.dtype) * self.weight
    return (out * F.silu(gate.float())).to(x.dtype)

class LinearAttention(nn.Module):
  def __init__(self, layer_id: int):
    super().__init__()

    self.layer_id = layer_id
    self.chunked_gdn = False

    self.in_proj_qkv = nn.Linear(hidden_size, conv_dim, bias=False)
    self.in_proj_a   = nn.Linear(hidden_size, linear_num_v_heads, bias=False)
    self.in_proj_b   = nn.Linear(hidden_size, linear_num_v_heads, bias=False)
    self.in_proj_z   = nn.Linear(hidden_size, v_dim, bias=False)

    self.conv1d = nn.Conv1d(
      in_channels=conv_dim,
      out_channels=conv_dim,
      kernel_size=linear_num_kernel,
      groups=conv_dim,
      padding=linear_num_kernel-1,
      bias=False,
    )

    self.dt_bias  = nn.Parameter(torch.ones(linear_num_v_heads))
    self.A_log    = nn.Parameter(torch.zeros(linear_num_v_heads))
    self.norm     = RMSNormGated(linear_head_dim)
    self.out_proj = nn.Linear(v_dim, hidden_size, bias=False)

  def forward(
    self, x: torch.Tensor, cache: Cache | None,
    *, tree_parents: list[int] | None = None,
    tree_conv_idx: torch.Tensor | None = None,
  ):
    seq_len = x.shape[0]

    qkv = self.in_proj_qkv(x)
    z = self.in_proj_z(x).view(seq_len, linear_num_v_heads, linear_head_dim)
    a = self.in_proj_a(x)
    b = self.in_proj_b(x)

    qkv_t = qkv.transpose(0, 1)
    if tree_parents is not None:
      conv_state = (
        qkv_t.new_zeros(conv_shape)
        if cache is None else cache.conv_state[self.layer_id]
      )
      all_qkv = torch.cat([conv_state, qkv_t], dim=1)
      w = self.conv1d.weight.squeeze(1)[:, None, :]
      # 与 Conv1d 一致，低精度输入先用 FP32 累加，再转回去做 SiLU。
      if all_qkv.dtype in (torch.float16, torch.bfloat16):
        all_qkv, w = all_qkv.float(), w.float()
      windows = all_qkv[:, tree_conv_idx]
      qkv = F.silu((windows * w).sum(dim=-1).to(qkv_t.dtype)).transpose(0, 1)
    elif cache is None or cache.is_prefill:
      if cache is not None:
        cache.upd_conv_cache(self.layer_id, qkv_t)
      qkv = F.silu(self.conv1d(qkv_t)[:, : seq_len]).transpose(0, 1)
    else:
      window = torch.cat([cache.conv_state[self.layer_id], qkv_t], dim=1)
      cache.upd_conv_cache(self.layer_id, qkv_t)
      qkv = F.silu(
        F.conv1d(window, self.conv1d.weight, groups=conv_dim),
      ).transpose(0, 1)

    q, k, v = torch.split(qkv, [qk_dim, qk_dim, v_dim], dim=-1)
    q = q.reshape(seq_len, linear_num_kq_heads, -1)
    k = k.reshape(seq_len, linear_num_kq_heads, -1)
    v = v.reshape(seq_len, linear_num_v_heads, -1)

    # 原地复制，不是拼接
    q = q.repeat_interleave(3, dim=1)
    k = k.repeat_interleave(3, dim=1)

    # 下面全部用 float32
    q = (
      F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * (linear_head_dim ** -0.5)
    )
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    v = v.float()
    # 这里和 transformer 的 Qwen3_5GatedDeltaNet 对齐，先 sigmoid 再转 float
    beta = b.sigmoid().float()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

    state = (
      torch.zeros(recur_shape, dtype=torch.float32, device=x.device)
      if cache is None else cache.recur_state[self.layer_id]
    )

    if tree_parents is None and self.chunked_gdn and seq_len >= 8:
      out, state = chunk_gated_delta(q, k, v, g, beta, state)
    else:
      out = torch.zeros_like(v)

      def step(t, st):
        kt = k[t][:, :, None]
        st = st * g[t].exp()[:, None, None]
        kv_mem = (st * kt).sum(dim=1)
        delta = (v[t] - kv_mem) * beta[t][:, None]
        st = st + kt * delta[:, None, :]
        out[t] = (st * q[t][:, :, None]).sum(dim=1)
        return st

      if tree_parents is None:
        for t in range(seq_len):
          state = step(t, state)
      else:
        rem_children = defaultdict(int)
        for p in tree_parents:
          rem_children[p] += 1
        states = {-1: state.clone()}
        for t, p in enumerate(tree_parents):
          rem_children[p] -= 1
          st = states[p].clone() if rem_children[p] > 0 else states.pop(p)
          st = step(t, st)
          if rem_children[t] > 0:
            states[t] = st

    if cache is not None and tree_parents is None:
      cache.upd_recur_cache(self.layer_id, state)

    out = out.to(x.dtype)
    out = self.norm(
      out.reshape(-1, linear_head_dim), z.reshape(-1, linear_head_dim),
    )
    return self.out_proj(out.reshape(seq_len, -1))

class DecoderBlock(nn.Module):
  def __init__(self, id: int):
    super().__init__()

    self.is_full = (id % block == 3)
    if self.is_full:
      self.self_attn = Attention(id)
    else:
      self.linear_attn = LinearAttention(id)

    self.mlp = MLP()
    self.input_layernorm = RMSNorm()
    self.post_attention_layernorm = RMSNorm()

  def forward(
    self, positions: torch.Tensor, x: torch.Tensor, cache: Cache | None,
    *, tree_parents: list[int] | None = None,
    tree_mask: torch.Tensor | None = None,
    tree_conv_idx: torch.Tensor | None = None,
  ):
    res = x
    x = self.input_layernorm(x)
    if self.is_full:
      x = self.self_attn(positions, x, cache, tree_mask=tree_mask)
    else:
      x = self.linear_attn(
        x, cache, tree_parents=tree_parents, tree_conv_idx=tree_conv_idx,
      )
    x = res + x

    res = x
    x = self.post_attention_layernorm(x)
    x = self.mlp(x)
    x = res + x

    return x

class Model(nn.Module):
  def __init__(self):
    super().__init__()
    self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
    self.layers = nn.ModuleList(
      [DecoderBlock(i) for i in range(num_hidden_layers)],
    )
    self.norm = RMSNorm()

  def forward(
    self, positions: torch.Tensor, input_ids: torch.Tensor, cache: Cache | None,
    *, hidden_layers: tuple[int, ...] = (),
    tree_parents: list[int] | None = None,
  ):
    x = self.embed_tokens(input_ids)
    tree_mask = tree_conv_idx = None
    if tree_parents is not None:
      prefix_len = cache.seq_len if cache is not None else 0
      tree_mask = _build_tree_mask(tree_parents, prefix_len, x.device)
      tree_conv_idx = _build_tree_conv_idx(
        tree_parents, linear_num_kernel - 1, x.device,
      )
    selected = {}
    for i, layer in enumerate(self.layers):
      x = layer(
        positions, x, cache, tree_parents=tree_parents,
        tree_mask=tree_mask, tree_conv_idx=tree_conv_idx,
      )
      if i in hidden_layers:
        selected[i] = x
    if cache is not None and tree_parents is None:
      cache.seq_len += input_ids.shape[0]
    x = self.norm(x)
    return (
      (x, tuple(selected[i] for i in hidden_layers)) if hidden_layers else x
    )

class LLM(nn.Module):
  def __init__(self, *, chunked_gdn: bool = False):
    super().__init__()
    self.model = Model()
    self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
    if chunked_gdn:
      for m in self.model.modules():
        if isinstance(m, LinearAttention):
          m.chunked_gdn = True

  def forward(
    self, positions: torch.Tensor, input_ids: torch.Tensor, cache: Cache | None,
    *, return_hidden: bool = False, logits_to_keep: int = 0,
    hidden_layers: tuple[int, ...] = (), tree_parents: list[int] | None = None,
  ):
    hidden = self.model(
      positions, input_ids, cache,
      hidden_layers=hidden_layers, tree_parents=tree_parents,
    )
    if hidden_layers:
      hidden, selected = hidden
    logits = self.lm_head(
      hidden[-logits_to_keep:] if logits_to_keep else hidden,
    )
    if hidden_layers:
      return logits, selected
    return (logits, hidden) if return_hidden else logits

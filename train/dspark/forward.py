import json
from pathlib import Path

from safetensors import safe_open
import torch
import torch.nn.functional as F
from torch import nn

from evo_infer.params import Params
from ..utils.ops import (
  RMSNorm, apply_interleaved_rope, encode_features, gated_mlp, rms_norm,
)

# 封装冻结的 Target 共享层（词嵌入、末层 norm、lm_head），避免整模型常驻显存。
class FrozenHeads:
  def __init__(self, embed_tokens, norm, lm_head):
    self.embed_tokens = embed_tokens
    self.norm         = norm
    self.lm_head      = lm_head

  @torch.no_grad()
  def target_logits(self, last_hidden):
    # 由缓存的 Target 末层隐状态直接还原词表 logits。
    return self.lm_head(self.norm(last_hidden))

def _head_name(name):
  return name.replace("model.language_model.", "model.", 1)

# 有分片索引时只打开包含这三个冻结参数的文件。
def load_frozen_heads(model_dir, device, dtype):
  m = Params().model
  embed = nn.Embedding(m.vocab_size, m.hidden_size)
  norm  = RMSNorm(m.hidden_size, m.rms_norm_eps)
  lm    = nn.Linear(m.hidden_size, m.vocab_size, bias=False)
  targets = {
    "model.embed_tokens.weight": embed.weight,
    "model.norm.weight":         norm.weight,
    "lm_head.weight":            lm.weight,
  }
  root  = Path(model_dir)
  index = root / "model.safetensors.index.json"
  if index.is_file():
    wmap = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    files = sorted({
      root / file for key, file in wmap.items() if _head_name(key) in targets
    })
  else:
    files = sorted(root.glob("*.safetensors"))
  assert files, f"no safetensors found in {model_dir}"
  loaded = set()
  for path in files:
    with torch.no_grad(), safe_open(str(path), framework="pt") as f:
      for name in f.keys():
        key = _head_name(name)
        if key not in targets:
          continue
        tensor = f.get_tensor(name)
        assert targets[key].shape == tensor.shape
        targets[key].copy_(tensor)
        loaded.add(key)
    if loaded == targets.keys():
      break
  missing = targets.keys() - loaded
  assert not missing, f"missing head weights: {missing}"
  for mod in (embed, norm, lm):
    mod.to(device=device, dtype=dtype).eval().requires_grad_(False)
  return FrozenHeads(embed, norm, lm)

def encode_ctx_kvs(drafter, hiddens, pos):
  m   = drafter.params.model
  d   = drafter.params.dspark
  ctx = encode_features(drafter.src_encoder, hiddens)
  shape = (*ctx.shape[:-1], d.num_kv_heads, d.head_dim)
  kvs   = []
  for layer in drafter.layers:
    h = rms_norm(ctx, layer.attn_norm.weight, layer.attn_norm.eps)
    k = apply_interleaved_rope(
      layer.k_proj(h).view(shape), pos[..., None], m.base,
    )
    kvs.append((k, layer.v_proj(h).view(shape)))
  return tuple(kvs)

# 训练期稠密 SDPA 单层前向：拼接历史上下文 KV 与当前打包块 KV。
def _layer_dense(layer, x, pos, ctx_kv, attn_mask):
  m, d    = layer.params.model, layer.params.dspark
  b, s, _ = x.shape
  nh, nkv = d.num_heads, d.num_kv_heads
  hd      = d.head_dim

  h = rms_norm(x, layer.attn_norm.weight, layer.attn_norm.eps)
  q = apply_interleaved_rope(
    layer.q_proj(h).view(b, s, nh, hd), pos[..., None], m.base,
  )
  k_blk = apply_interleaved_rope(
    layer.k_proj(h).view(b, s, nkv, hd), pos[..., None], m.base,
  )
  v_blk = layer.v_proj(h).view(b, s, nkv, hd)

  k_ctx, v_ctx = ctx_kv
  k   = torch.cat((k_ctx, k_blk), dim=1).transpose(1, 2)
  v   = torch.cat((v_ctx, v_blk), dim=1).transpose(1, 2)
  out = F.scaled_dot_product_attention(
    q.transpose(1, 2), k, v, attn_mask=attn_mask, enable_gqa=nh != nkv,
  )
  x = x + layer.attn_out(out.transpose(1, 2).reshape(b, s, nh * hd))
  return x + gated_mlp(layer.ffn, x)

# 将多个块/前缀打包成一条序列并行跑完所有层：
# 每个位置只能看见自身起点之前的 ctx（ctx_pos < seq_starts）与块内可见区。
def _run_packed(drafter, ctx_kvs, x, pos, seq_starts, intra_mask):
  ctx_pos  = torch.arange(ctx_kvs[0][0].size(0), device=x.device)
  ctx_mask = ctx_pos[None, :] < seq_starts[:, None]
  mask     = torch.cat((ctx_mask, intra_mask), dim=1)[None, None]
  x, pos   = x[None], pos[None]
  for layer, (k_ctx, v_ctx) in zip(drafter.layers, ctx_kvs):
    x = _layer_dense(layer, x, pos, (k_ctx[None], v_ctx[None]), mask)
  norm = drafter.out_norm
  return rms_norm(x, norm.weight, norm.eps)[0]

# Mode A 并行前向：打包 [anchor_tok, MASK * normal_size]，块内全双向可见，
# 仅返回 normal_size 个 MASK 位的隐状态。
def blocks_hidden(drafter, ctx_kvs, starts, start_tokens, embed_tokens):
  dev    = starts.device
  n, s   = len(starts), drafter.normal_size + 1
  x      = drafter.pack_blocks(embed_tokens(start_tokens)).reshape(n * s, -1)
  pos    = (starts[:, None] + torch.arange(s, device=dev)).reshape(n * s)
  blk_id = torch.arange(n, device=dev).repeat_interleave(s)
  intra  = blk_id[:, None] == blk_id[None, :]
  h      = _run_packed(drafter, ctx_kvs, x, pos, starts[blk_id], intra)
  return h.view(n, s, -1)[:, 1:]

# Teacher-forcing 计算 Mode A 的词表 logits（base + Markov 偏置）与置信度预测，
# ConfHead 输入做 detach，避免置信度损失干扰主干和 MarkovHead。
def score_blocks(
  drafter, h, start_tokens, target_tokens, embed_tokens, base_logits,
):
  prev = torch.cat((start_tokens[:, None], target_tokens[:, :-1]), dim=1)
  head = drafter.markov
  m    = head.gate(h).sigmoid() * head.in_proj(embed_tokens(prev))
  conf = drafter.conf_head.logits(h.detach(), m.detach()).sigmoid()
  return base_logits + head.w2(m), conf

# Mode B 因果前向：将多个已知前缀 span 打包并行计算，每个 span 内严格因果可见。
def prefix_hidden(
  drafter, ctx_kvs, starts, prefix_tokens, span_lens, embed_tokens,
):
  dev      = prefix_tokens.device
  lens_t   = torch.tensor(span_lens, dtype=torch.long, device=dev)
  span_id  = torch.arange(len(span_lens), device=dev).repeat_interleave(lens_t)
  offs     = torch.cat([torch.arange(l, device=dev) for l in span_lens])
  starts_t = torch.tensor(starts, dtype=torch.long, device=dev)
  intra    = (span_id[:, None] == span_id[None, :]) & (
    offs[:, None] >= offs[None, :]
  )
  return _run_packed(
    drafter, ctx_kvs, embed_tokens(prefix_tokens), starts_t[span_id] + offs,
    starts_t[span_id], intra,
  )

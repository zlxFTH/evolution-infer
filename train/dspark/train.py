import torch
import torch.nn.functional as F

from ..utils.common import model_device
from .data import (
  block_positions, branch_prefix_spans, chunk_prefix_spans, prefix_positions,
  strided_anchors,
)
from .forward import blocks_hidden, encode_ctx_kvs, prefix_hidden, score_blocks
from .loss import mean_losses, mode_a_loss, mode_b_loss

def _autocast(device, heads):
  dt = heads.lm_head.weight.dtype
  return torch.autocast(device.type, dtype=dt, enabled=dt != torch.float32)

# 每个分块只搬运需要的历史，在对应位置还原教师分布。
def _prepare_chunk(heads, item, length, positions):
  dev = positions.device
  hidden = tuple(
    h[:length].to(dev, non_blocking=True) for h in item["selected"]
  )
  ids = torch.tensor(item["tokens"][:length + 1], dtype=torch.long, device=dev)
  with torch.no_grad(), _autocast(dev, heads):
    target = heads.target_logits(hidden[-1][positions])
  return ids, hidden, target

def _block_loss(drafter, heads, item, chunk):
  dev    = model_device(drafter)
  size   = drafter.params.dspark.normal_size
  length = max(chunk) + size
  anchors, steps = block_positions(chunk, size, dev)
  ids, hidden, target = _prepare_chunk(heads, item, length, steps)
  starts = ids[anchors]
  # 编码和前向共用 autocast 缓存，保持共享投影权重的 BF16 梯度累加顺序。
  with _autocast(dev, heads):
    ctx = encode_ctx_kvs(drafter, hidden, torch.arange(length, device=dev))
    h   = blocks_hidden(drafter, ctx, anchors, starts, heads.embed_tokens)
    logits, conf = score_blocks(
      drafter, h, starts, ids[steps + 1], heads.embed_tokens, heads.lm_head(h),
    )
  return mode_a_loss(logits, target, conf)

def _prefix_loss(drafter, heads, item, starts, lens, wrongs):
  dev    = model_device(drafter)
  length = max(s + n for s, n in zip(starts, lens))
  pos, _, _ = prefix_positions(starts, lens, wrongs, dev)
  ids, hidden, target = _prepare_chunk(heads, item, length, pos)
  with _autocast(dev, heads):
    ctx = encode_ctx_kvs(drafter, hidden, torch.arange(length, device=dev))
    h   = prefix_hidden(
      drafter, ctx, starts, ids[pos], lens, heads.embed_tokens,
    )
    logits = heads.lm_head(h)
  return mode_b_loss(logits, target)

def backward_dual_loss(
  drafter, heads, items, rng, stride, offset,
  chunk_anchors, chunk_prefix_tokens,
):
  s, d = drafter.params.spec, drafter.params.dspark

  # 按样本顺序抽样一次，先算出整个 batch 的分母，再分块反传。
  plans = []
  n_anchors = n_prefix = n_spans = 0
  for item in items:
    anchors = strided_anchors(item["anchors"], stride, offset)
    spans = branch_prefix_spans(
      item["tokens"], item["copy_segs"], s.min_copy, d.mix_size, rng,
    )
    starts, lens, _ = spans
    n_anchors += len(anchors)
    n_prefix  += sum(lens)
    n_spans   += len(starts)
    plans.append((item, anchors, spans))

  n_block = n_anchors * d.normal_size
  n_total = n_block + n_prefix
  blk_sum = pre_sum = 0.0

  for item, anchors, spans in plans:
    # Mode A 按分块内的草稿 token 数加权，块内保留位置衰减。
    for i in range(0, len(anchors), chunk_anchors):
      chunk = anchors[i : i + chunk_anchors]
      count = len(chunk) * d.normal_size
      loss  = _block_loss(drafter, heads, item, chunk)
      (loss * (count / n_total)).backward()
      blk_sum += loss.item() * count

    # Mode B 按分块内的前缀 token 数加权。
    for starts, lens, wrongs in chunk_prefix_spans(*spans, chunk_prefix_tokens):
      count = sum(lens)
      loss  = _prefix_loss(drafter, heads, item, starts, lens, wrongs)
      (loss * (count / n_total)).backward()
      pre_sum += loss.item() * count

  total, block, prefix = mean_losses(blk_sum, pre_sum, n_block, n_prefix)
  return {
    "total":        total,
    "block":        block,
    "prefix":       prefix,
    "num_anchors":  n_anchors,
    "num_prefix":   n_prefix,
    "num_branches": n_spans,
  }

STS_STEPS = 200
STS_LR    = 0.05

# 逐位温度标定（Sequential Temperature Scaling）：
# 固定前 k-1 位标定后的累积存活概率，拟合第 k 位温度以校准前缀存活估计。
def fit_sts_temperatures(conf_logits, accept_labels):
  logits, labels = conf_logits.float(), accept_labels.float()
  dev = logits.device
  temps = torch.ones(logits.size(1), device=dev)
  prefix_surv = labels.cumprod(1)
  prev = torch.ones_like(prefix_surv[:, 0])
  for k in range(logits.size(1)):
    log_t = torch.zeros((), device=dev, requires_grad=True)
    opt = torch.optim.Adam([log_t], lr=STS_LR)
    for _ in range(STS_STEPS):
      opt.zero_grad()
      surv = (prev * (logits[:, k] / log_t.exp()).sigmoid()).clamp(
        1e-6, 1.0 - 1e-6,
      )
      F.binary_cross_entropy(surv, prefix_surv[:, k]).backward()
      opt.step()
    temps[k] = log_t.exp().detach()
    prev = prev * (logits[:, k] / temps[k]).sigmoid()
  return temps

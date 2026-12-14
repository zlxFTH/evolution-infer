import torch

from ..utils.common import model_device
from .data import (
  block_positions, branch_prefix_spans, chunk_prefix_spans, prefix_positions,
  strided_anchors,
)
from .forward import blocks_hidden, prefix_hidden, score_blocks, verify_pair
from .loss import (
  dspark_loss, mean_losses, prefix_distill_loss, verify_head_loss,
)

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
    ctx = drafter.encode(hidden, torch.arange(length, device=dev))
    h   = blocks_hidden(drafter, ctx, anchors, starts, heads.embed_tokens)
    logits, conf = score_blocks(
      drafter, h, starts, ids[steps + 1], heads.embed_tokens, heads.lm_head(h),
    )
  return dspark_loss(logits, conf, target, drafter.params)

def _prefix_loss(drafter, heads, item, starts, lens, wrongs):
  dev    = model_device(drafter)
  length = max(s + n for s, n in zip(starts, lens))
  pos, ends, wrong = prefix_positions(starts, lens, wrongs, dev)
  ids, hidden, target = _prepare_chunk(heads, item, length, pos)
  tokens = ids[pos]
  with _autocast(dev, heads):
    ctx = drafter.encode(hidden, torch.arange(length, device=dev))
    h   = prefix_hidden(drafter, ctx, starts, tokens, lens, heads.embed_tokens)
    logits = heads.lm_head(h)
  loss = prefix_distill_loss(logits, target, drafter.params)
  with _autocast(dev, heads):
    pos_z, neg_z = verify_pair(drafter, heads, h, ids[pos + 1], ends, wrong)
    pos_loss, neg_loss = verify_head_loss(pos_z, neg_z)
  return loss, pos_loss, neg_loss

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
  blk_sum = pre_sum = pos_sum = neg_sum = 0.0

  for item, anchors, spans in plans:
    # Mode A 按分块内的草稿 token 数加权，块内保留位置衰减。
    for i in range(0, len(anchors), chunk_anchors):
      chunk = anchors[i : i + chunk_anchors]
      count = len(chunk) * d.normal_size
      loss  = _block_loss(drafter, heads, item, chunk)
      (loss * (count / n_total)).backward()
      blk_sum += loss.item() * count

    # Mode B 每个前缀 token 对应一个正例，每个分歧点对应一个负例。
    for starts, lens, wrongs in chunk_prefix_spans(*spans, chunk_prefix_tokens):
      count = sum(lens)
      pre, pos, neg = _prefix_loss(drafter, heads, item, starts, lens, wrongs)
      w_pre = count / n_total
      w_pos = 0.5 * (count / n_prefix)
      w_neg = 0.5 * (len(starts) / n_spans)
      (w_pre * pre + w_pos * pos + w_neg * neg).backward()
      pre_sum += pre.item() * count
      pos_sum += pos.item() * count
      neg_sum += neg.item() * len(starts)

  total, block, prefix, verify = mean_losses(
    blk_sum, pre_sum, pos_sum, neg_sum, n_block, n_prefix, n_spans,
  )
  return {
    "total":        total,
    "block":        block,
    "prefix":       prefix,
    "verify":       verify,
    "num_anchors":  n_anchors,
    "num_prefix":   n_prefix,
    "num_branches": n_spans,
  }

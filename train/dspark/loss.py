import torch
import torch.nn.functional as F

def fenbu_loss(p_logits, q_logits):
  log_p = F.log_softmax(p_logits.float(), dim=-1)
  q     = F.softmax(q_logits.detach().float(), dim=-1)
  ce    = -(q * log_p).sum(-1)
  tv    = 0.5 * (log_p.exp() - q).abs().sum(-1)
  return ce, tv

DSPARK_LOSS_DECAY_GAMMA = 4.0

def mode_a_loss(draft_logits, target_logits, confidence_probs):
  ce, tv = fenbu_loss(draft_logits, target_logits)
  conf   = F.binary_cross_entropy(
    confidence_probs.float(), (1.0 - tv).clamp(0.0, 1.0).detach(),
    reduction="none",
  )
  token_loss = ce + tv + conf

  k = torch.arange(draft_logits.size(1), device=draft_logits.device)
  w = torch.exp(-k.float() / DSPARK_LOSS_DECAY_GAMMA)
  w = w / w.sum()

  block_loss = (token_loss * w).sum(dim=1)
  return block_loss.mean()

def mode_b_loss(prefix_logits, target_logits):
  ce, tv = fenbu_loss(prefix_logits, target_logits)
  return ce.mean() + tv.mean()

# 训练和验证共用分母，Mode A 与 Mode B 按总 token 数加权。
def mean_losses(blk_sum, pre_sum, n_block, n_prefix):
  block  = blk_sum / n_block
  prefix = pre_sum / n_prefix if n_prefix else 0.0
  total  = (blk_sum + pre_sum) / (n_block + n_prefix)
  return total, block, prefix

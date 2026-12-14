import torch
import torch.nn.functional as F

STS_STEPS = 200
STS_LR    = 0.05

# 保留教师分布的交叉熵，减掉教师熵会改变报告中的 loss 数值。
def _distill_terms(logits, target_logits):
  log_p = F.log_softmax(logits.float(), dim=-1)
  q     = F.softmax(target_logits.detach().float(), dim=-1)
  ce    = -(q * log_p).sum(-1)
  l1    = (log_p.exp() - q).abs().sum(-1)
  return ce, l1

# Mode A 按草稿位置衰减，置信度头拟合单步接受概率。
def dspark_loss(draft_logits, conf_probs, target_logits, params):
  d      = params.dspark
  ce, l1 = _distill_terms(draft_logits, target_logits)
  tv     = 0.5 * l1
  conf   = F.binary_cross_entropy(
    conf_probs.float(), (1.0 - tv).clamp(0.0, 1.0).detach(), reduction="none",
  )
  # 越靠前的草稿位越影响前缀存活，按 exp(-k / gamma) 指数衰减加权。
  w = (
    -torch.arange(draft_logits.size(1), device=draft_logits.device).float()
    / d.loss_decay_gamma
  ).exp()
  loss = ce + d.tv_weight * tv + conf
  return (loss * (w / w.sum())).sum(1).mean()

# Mode B（已知前缀因果预测）蒸馏损失：全前缀 token 的平均交叉熵 + TV。
def prefix_distill_loss(prefix_logits, target_logits, params):
  ce, l1 = _distill_terms(prefix_logits, target_logits)
  tv     = 0.5 * l1.mean()
  return ce.mean() + params.dspark.tv_weight * tv

def verify_head_loss(pos_z, neg_z):
  bce_pos = F.binary_cross_entropy_with_logits(pos_z, torch.ones_like(pos_z))
  bce_neg = F.binary_cross_entropy_with_logits(neg_z, torch.zeros_like(neg_z))
  return bce_pos, bce_neg

# 训练和验证共用分母。蒸馏按 token 加权，验证头的正负例各占一半。
def mean_losses(blk_sum, pre_sum, pos_sum, neg_sum, n_block, n_prefix, n_spans):
  block  = blk_sum / n_block
  prefix = pre_sum / n_prefix if n_prefix else 0.0
  verify = (
    0.5 * (pos_sum / n_prefix + neg_sum / n_spans) if n_spans else 0.0
  )
  total = (blk_sum + pre_sum) / (n_block + n_prefix) + verify
  return total, block, prefix, verify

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

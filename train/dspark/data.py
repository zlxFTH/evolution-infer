import torch
from torch.utils.data import Dataset

from ..utils.data import conversation_spans
from ..utils.features import load_cached

# 构造单条样本的全部合法 Mode A 锚点池（保证每个锚点后有 normal_size 个目标）。
def training_example(row, normal_size):
  tokens, spans, copy_segs = conversation_spans(row)
  anchors = [
    pos for gen_start, turn_end in spans
    for pos in range(max(1, gen_start - 1), turn_end - normal_size)
  ]
  return (tokens, anchors, copy_segs) if anchors else None

# 按 stride 等距抽取锚点，每轮使用同一随机偏移。
def strided_anchors(anchors_pool, stride, offset):
  picked = anchors_pool[offset :: stride]
  return picked if picked else anchors_pool[:1]

# 每个子桶的首位置决定该续词何时可见，后续每次出现都可成为训练位置。
def _mark_branches(sub, length, dp_start, marks):
  earliest = sorted((ps[0], tok) for tok, ps in sub.items())
  for tok, positions in sub.items():
    if len(positions) < 2:
      continue
    first_other = earliest[1][0] if earliest[0][1] == tok else earliest[0][0]
    for p in positions[1:]:
      r = p + length
      if dp_start[r] < 0 or first_other >= p:
        continue
      wrongs = marks.setdefault(r, set())
      for start, other in earliest:
        if start >= p:
          break
        if other != tok:
          wrongs.add(other)

# Mode B 收集分歧右端点，随机抽取互不重叠的前缀与历史错词。
def branch_prefix_spans(tokens, copy_segs, min_copy, max_len, rng):
  n = len(tokens)
  if n <= min_copy or not copy_segs:
    return [], [], []

  # 记录右端点所在的 DP 区间，额外标记复制越过区间末尾的错词。
  dp_start = [-1] * n
  marks    = {}
  for seg_start, src_l, src_r, turn_end in copy_segs:
    seg_end = seg_start + (src_r - src_l)
    for p in range(seg_start + min_copy, min(seg_end, n)):
      dp_start[p] = seg_start
    if (
      seg_end < turn_end and src_r <= seg_start
      and tokens[src_r] != tokens[seg_end]
    ):
      dp_start[seg_end] = seg_start
      marks.setdefault(seg_end, set()).add(tokens[src_r])

  # 逐层细分相同前缀的桶，保留后面还能匹配至少一次的子桶。
  buckets = {}
  for i in range(n - 1):
    buckets.setdefault(tokens[i], []).append(i)
  active = [ps for ps in buckets.values() if len(ps) >= 2]
  for length in range(1, max_len + 1):
    if not active:
      break
    nxt = []
    for positions in active:
      sub = {}
      for p in positions:
        if p + length < n:
          sub.setdefault(tokens[p + length], []).append(p)
      nxt.extend(ps for ps in sub.values() if len(ps) >= 2)
      if length >= min_copy and len(sub) >= 2:
        _mark_branches(sub, length, dp_start, marks)
    active = nxt

  # 打乱右端点并按不重叠区间保留，再按起点排序以减小分块历史长度。
  order  = sorted(marks)
  rng.shuffle(order)
  used   = bytearray(n)
  picked = []
  for r in order:
    seg_start = dp_start[r]
    max_d     = min(max_len, r - seg_start)
    if seg_start < 0 or max_d < min_copy:
      continue
    d     = rng.randint(min_copy, max_d)
    start = r - d
    if any(used[start:r]):
      continue
    used[start:r] = b"\x01" * d
    cands = sorted(marks[r])
    picked.append((start, d, cands[rng.randrange(len(cands))]))
  picked.sort()
  if not picked:
    return [], [], []
  starts, lens, wrongs = zip(*picked)
  return list(starts), list(lens), list(wrongs)

# 将 Mode B 的多个前缀 span 按 token 上限贪心打包分块，控制单次反传显存。
def chunk_prefix_spans(starts, lens, wrongs, max_tokens):
  chunks = []
  i, total = 0, len(starts)
  while i < total:
    j, acc = i, 0
    while j < total and (j == i or acc + lens[j] <= max_tokens):
      acc += lens[j]
      j   += 1
    chunks.append((starts[i:j], lens[i:j], wrongs[i:j]))
    i = j
  return chunks

class DSparkDataset(Dataset):
  def __init__(self, items, normal_size):
    self.items       = items
    self.normal_size = normal_size

  def __len__(self):
    return len(self.items)

  def __getitem__(self, idx):
    row, path = self.items[idx]
    ex = training_example(row, self.normal_size)
    if ex is None:
      return None
    tokens, anchors, copy_segs = ex
    selected = None if path is None else load_cached(path, mmap=False)
    return {
      "tokens":    tokens,
      "anchors":   anchors,
      "copy_segs": copy_segs,
      "selected":  selected,
    }

def block_positions(chunk, size, device):
  anchors = torch.tensor(chunk, dtype=torch.long, device=device)
  steps   = anchors[:, None] + torch.arange(size, device=device)
  return anchors, steps

def prefix_positions(starts, lens, wrongs, device):
  pos = torch.cat([
    torch.arange(s, s + length, dtype=torch.long, device=device)
    for s, length in zip(starts, lens)
  ])
  # 每个前缀的最后一个位置负责预测分歧处的 token。
  ends = torch.tensor(lens, dtype=torch.long, device=device).cumsum(0) - 1
  return pos, ends, torch.tensor(wrongs, dtype=torch.long, device=device)

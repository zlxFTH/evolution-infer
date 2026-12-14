def row_turns(row):
  return row["turns"] if "turns" in row else [row]

def token_ids(row):
  tokens = []
  for turn in row_turns(row):
    tokens.extend(turn["prompt_ids"])
    tokens.extend(turn["cot_ids"])
    tokens.extend(turn["output_ids"])
  return tokens

# 助手回复为 [start, end)，其中 [start, out) 是思考过程。
def reply_spans(row):
  end = 0
  for turn in row_turns(row):
    start = end + len(turn["prompt_ids"])
    out   = start + len(turn["cot_ids"])
    end   = out + len(turn["output_ids"])
    yield turn, start, out, end

# copy_segs 每项为 (目标起点, 来源左端, 来源右端, 本轮终点)，右端均不含。
def conversation_spans(row):
  spans, copy_segs = [], []
  for turn, start, out, end in reply_spans(row):
    if start < end:
      spans.append((start, end))
    # DP 的 i 相对当前分段，来源 [l, r) 已经是全局坐标。
    for offset, key in ((start, "copy_cot"), (out, "copy_output")):
      for i, l, r in turn.get(key, ()):
        copy_segs.append((offset + i, l, r, end))
  return token_ids(row), spans, copy_segs

# 左右定位器按标注顺序取起点和中点，保证剩余长度至少为 min_copy。
def copy_positions(copy_segs, min_copy):
  for start, l, r, _ in copy_segs:
    size = r - l
    if size < min_copy:
      continue
    yield start, l, r
    mid = min(size // 2, size - min_copy)
    if mid > 0:
      yield start + mid, l + mid, r

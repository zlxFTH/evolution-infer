from collections import defaultdict, deque

MIN_COPY = 5
COPY_COST = 4

def index_segment(starts, tokens, seg):
  """Index a (start, stop, kind) segment in token order."""
  start, stop, kind = seg
  for l in range(start, stop - MIN_COPY + 1):
    starts[tuple(tokens[l:l + MIN_COPY])].append((l, stop, kind))

def copy_spans(tokens, seg, starts):
  """Return spans as [target-relative start, absolute source start, end]."""
  offset, seg_end, _ = seg
  n = seg_end - offset
  if n < MIN_COPY:
    return []

  dp = [(0, 0)] * (n + 1)
  chosen_end = {}
  ends = deque()
  next_matches = {}
  for i in range(n - MIN_COPY, -1, -1):
    pos = offset + i
    matches = {}
    longest = 0
    for l, stop, _ in starts[tuple(tokens[pos:pos + MIN_COPY])]:
      if l + MIN_COPY > pos:
        break
      limit = min(pos, stop) - l
      length = min(limit, n - i, 1 + next_matches.get(l + 1, MIN_COPY - 1))
      matches[l] = length
      longest = max(longest, length)
    next_matches = matches

    # Maximize net gain, then prefer fewer spans; the deque ranks end points.
    dp[i] = dp[i + 1]
    end = i + MIN_COPY
    score, neg_cnt = dp[end]
    key = end + score, neg_cnt
    while ends and ends[-1][1] < key:
      ends.pop()
    ends.append((end, key))
    right = i + max(longest, MIN_COPY - 1)
    while ends and ends[0][0] > right:
      ends.popleft()
    if ends:
      end, (score, neg_cnt) = ends[0]
      cand = score - i - COPY_COST, neg_cnt - 1
      if cand >= dp[i]:
        dp[i] = cand
        chosen_end[i] = end

  spans = []
  i = 0
  while i < n:
    if i not in chosen_end:
      i += 1
      continue
    end = chosen_end[i]
    length = end - i
    pos = offset + i
    target = tokens[pos:pos + length]
    best_l, best_key = -1, None
    for l, stop, kind in starts[tuple(target[:MIN_COPY])]:
      if l + length > pos:
        break
      if l + length > stop or tokens[l:l + length] != target:
        continue
      overlap = 0
      while (
        overlap < l and tokens[l - 1 - overlap] == tokens[pos - 1 - overlap]
      ):
        overlap += 1
      key = 2 - kind, overlap, l
      if best_key is None or key > best_key:
        best_l, best_key = l, key
    spans.append([i, best_l, best_l + length])
    i = end
  return spans

def copy_spans_multi(tokens, segs, target_idx):
  starts = defaultdict(list)
  for seg in segs[:target_idx + 1]:
    index_segment(starts, tokens, seg)
  return copy_spans(tokens, segs[target_idx], starts)

def annotate_turns(turns):
  """Write copy_cot and copy_output into each tokenized turn."""
  tokens, segs = [], []
  fields = "prompt", "cot", "output"
  for turn in turns:
    for kind, field in enumerate(fields):
      start = len(tokens)
      tokens.extend(turn[f"{field}_ids"])
      segs.append((start, len(tokens), kind))

  # Grow the visible index once, rather than re-indexing for each target.
  starts = defaultdict(list)
  for idx, seg in enumerate(segs):
    index_segment(starts, tokens, seg)
    kind = seg[2]
    if kind:
      turns[idx // 3][f"copy_{fields[kind]}"] = copy_spans(tokens, seg, starts)

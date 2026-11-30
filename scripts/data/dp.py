from collections import defaultdict, deque

MIN_COPY = 5
COPY_COST = 4

def max_match(a, p, lim, pos, nxt):
  cur = {}
  for l, r, _ in pos[tuple(a[p : p + MIN_COPY])]:
    if l + MIN_COPY > p:
      break
    cap = min(min(p, r) - l, lim)
    cur[l] = min(cap, 1 + nxt.get(l + 1, MIN_COPY - 1))
  return cur, max(cur.values(), default=0)

def pick_src(a, p, m, pos):
  t = a[p : p + m]
  best = (-1, -1, -1)
  for l, r, k in pos[tuple(t[:MIN_COPY])]:
    if l + m > p:
      break
    if l + m <= r and a[l : l + m] == t:
      ov = 0
      while ov < l and a[l - 1 - ov] == a[p - 1 - ov]:
        ov += 1
      best = max(best, (2 - k, ov, l))
  return best[2]

def dp(a, seg, pos):
  L, R, _ = seg
  n = R - L
  f, to = [(0, 0)] * (n + 1), [0] * n
  q, nxt = deque(), {}
  for i in range(n - MIN_COPY, -1, -1):
    nxt, mx = max_match(a, L + i, n - i, pos, nxt)
    j = i + MIN_COPY
    v = (j + f[j][0], f[j][1])
    while q and q[-1][1] < v:
      q.pop()
    q.append((j, v))
    while q and q[0][0] > i + mx:
      q.popleft()
    f[i] = f[i + 1]
    if q:
      j, (s, c) = q[0]
      cand = (s - i - COPY_COST, c - 1)
      if cand >= f[i]:
        f[i], to[i] = cand, j
  ans, i = [], 0
  while i < n:
    if to[i]:
      m = to[i] - i
      l = pick_src(a, L + i, m, pos)
      ans.append([i, l, l + m])
    i = to[i] or i + 1
  return ans

# 全局调用接口，给所有 turns(T) 标区间
def mark_interval(T):
  a, segs = [], []
  keys = "prompt", "cot", "output"
  for t in T:
    for k, key in enumerate(keys):
      l = len(a)
      a.extend(t[f"{key}_ids"])
      segs.append((l, len(a), k))
  pos = defaultdict(list)
  for i, seg in enumerate(segs):
    l, r, k = seg
    for j in range(l, r - MIN_COPY + 1):
      pos[tuple(a[j : j + MIN_COPY])].append((j, r, k))
    if k:
      T[i // 3][f"copy_{keys[k]}"] = dp(a, seg, pos)

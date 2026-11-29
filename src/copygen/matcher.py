from collections import defaultdict

MIN_MATCH = 5
MIN_COPY = 1
MAX_CANDIDATES = 8

class SuffixMatcher:
  """在按段连续追加的可见上文中匹配后缀；ends 存储右开端点。"""

  def __init__(self, ctx_ids=(), seg=0):
    self.tokens: list[int] = []
    self.segs: list[int] = []
    self.ends: defaultdict[int, list[int]] = defaultdict(list)
    self.seg_ends: dict[int, int] = {}
    self.lengths: dict[int, int] = {}
    self.longest = 0
    self.cur_seg: int | None = None
    self.add_segment(ctx_ids, seg)

  def _index(self, tok: int, seg: int):
    self.tokens.append(tok)
    self.segs.append(seg)
    end = len(self.tokens)
    self.ends[tok].append(end)
    self.seg_ends[seg] = end

  def add_segment(self, ctx_ids, seg: int):
    for tok in ctx_ids:
      self._index(tok, seg)

  def append(self, tok: int, seg: int = 2):
    if self.cur_seg is not None and seg != self.cur_seg:
      self.lengths = {}
    self.cur_seg = seg
    self.lengths = {
      end: 1 + (
        self.lengths.get(end - 1, 0)
        if end >= 2 and self.segs[end - 1] == self.segs[end - 2] else 0
      )
      for end in self.ends.get(tok, ())
    }
    self.longest = max(self.lengths.values(), default=0)
    self._index(tok, seg)

  def candidates(self, max_cands=MAX_CANDIDATES):
    return sorted(
      end for end, length in self.lengths.items()
      if length == self.longest and end < self.seg_ends[self.segs[end - 1]]
    )[:max_cands]

  def fallback(self, tok: int, max_cands=MAX_CANDIDATES):
    return [end - 1 for end in self.ends.get(tok, ())][:max_cands]

  def slice_draft(self, start: int, max_len: int):
    seg_end = self.seg_ends[self.segs[start]]
    return self.tokens[start : min(start + max_len, seg_end)]

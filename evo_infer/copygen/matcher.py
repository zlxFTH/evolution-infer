from collections import defaultdict

MIN_MATCH = 5
MIN_COPY = 1
MAX_CANDIDATES = 8

class SuffixMatcher:
  """在按段连续追加的可见上文中匹配后缀。

  ends 存储右开端点。
  """

  def __init__(self, ctx_ids=(), seg=0):
    self.tokens = []
    self.segs = []
    self.ends = defaultdict(list)
    self.seg_ends = []
    self.lengths = {}
    self.longest = 0
    self.cur_seg = None
    self.add_segment(ctx_ids, seg)

  def _start_segment(self, seg):
    if seg != self.cur_seg:
      self.cur_seg = seg
      self.seg_ends.append(len(self.tokens))
      self.lengths = {}
      self.longest = 0

  def _index(self, tok):
    self.tokens.append(tok)
    # A stage ID can recur in later turns; each run has its own end.
    self.segs.append(len(self.seg_ends) - 1)
    end = len(self.tokens)
    self.ends[tok].append(end)
    self.seg_ends[-1] = end

  def add_segment(self, ctx_ids, seg):
    for tok in ctx_ids:
      self._start_segment(seg)
      self._index(tok)

  def append(self, tok, seg=2):
    self._start_segment(seg)
    self.lengths = {
      end: 1 + (
        self.lengths.get(end - 1, 0)
        if end >= 2 and self.segs[end - 1] == self.segs[end - 2] else 0
      )
      for end in self.ends.get(tok, ())
    }
    self.longest = max(self.lengths.values(), default=0)
    self._index(tok)

  def candidates(self, max_cands=MAX_CANDIDATES):
    return sorted(
      end for end, length in self.lengths.items()
      if length == self.longest and end < self.seg_ends[self.segs[end - 1]]
    )[:max_cands]

  def fallback(self, tok, max_cands=MAX_CANDIDATES):
    return [end - 1 for end in self.ends.get(tok, ())][:max_cands]

  def slice_draft(self, start, max_len):
    seg_end = self.seg_ends[self.segs[start]]
    return self.tokens[start : min(start + max_len, seg_end)]

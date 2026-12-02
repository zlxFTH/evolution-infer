import torch

from .common import BLOCK_SIZE, StageTracker, StartIndex, summarize_blocks

class BlockCache:
  def __init__(self, features):
    self.features = features
    blocks = (len(features) + BLOCK_SIZE - 1) // BLOCK_SIZE
    self.sums = features.new_empty((blocks, features.shape[-1]))
    self.maxes = torch.empty_like(self.sums)

  def update(self, start, end):
    block = start // BLOCK_SIZE
    sums, maxes = summarize_blocks(self.features[block * BLOCK_SIZE : end])
    self.sums[block : block + len(sums)] = sums
    self.maxes[block : block + len(maxes)] = maxes

  def summaries(self, visible):
    blocks = (visible + BLOCK_SIZE - 1) // BLOCK_SIZE
    return self.sums[:blocks], self.maxes[:blocks]

class Session:
  def __init__(self, model, prompt_ids, max_new_tokens, cot_end_ids):
    self.model = model
    self.prompt_len = len(prompt_ids)
    self.stage = StageTracker(cot_end_ids)
    self.visible = 0
    weight = model.seg_emb.weight
    capacity = self.prompt_len + max_new_tokens
    self.x = weight.new_empty((capacity, weight.size(1)))
    self.end_head = getattr(model, "end_head", None)
    self.end_cache = None
    if self.end_head is not None:
      if self.end_head.mlp_span is None:
        self.end_cache = BlockCache(self.x)
      else:
        eos = self.end_head.h_eos
        self.end_cache = BlockCache(eos.new_empty((len(self.x), eos.numel())))

  @torch.no_grad()
  def commit(self, ids, hidden, *, segments=None):
    if not len(ids):
      return
    if segments is None:
      n_prompt = max(0, min(len(ids), self.prompt_len - self.visible))
      segments = self.stage.segments(ids[:n_prompt], prompt=True)
      segments += self.stage.segments(ids[n_prompt:])
    seg_ids = self.x.new_tensor(segments, dtype=torch.long)
    self.commit_encoded(ids, self.model.encode_step(hidden, seg_ids))

  @torch.no_grad()
  def commit_encoded(self, ids, encoded):
    """Commit features whose segment embeddings are already applied."""
    start = self.visible
    end = start + len(ids)
    if start == end:
      return
    n_prompt = max(0, min(len(ids), self.prompt_len - start))
    self.x[start:end] = encoded
    if self.end_cache is not None:
      if self.end_head.mlp_span is not None:
        self.end_cache.features[start:end] = self.end_head.mlp_span(encoded)
      self.end_cache.update(start, end)
    self.update(end, ids[n_prompt:])
    self.visible = end

  def update(self, end, generated):
    pass

  def end_features(self):
    if self.end_cache is None:
      return None, None
    return (
      self.end_cache.features[:self.visible],
      self.end_cache.summaries(self.visible),
    )

  def start_positions(self, next_id):
    return range(self.visible - self.model.min_copy + 1)

  @torch.no_grad()
  def propose(self, history, hidden, next_id, budget) -> list[int]:
    if budget < self.model.min_copy or self.visible < self.model.min_copy:
      return []
    span = self.locate(next_id)
    if span is None:
      return []
    left, right = span
    return history[left : min(right, left + budget)]

class IndexedSession(Session):
  def __init__(
    self, model, prompt_ids, max_new_tokens, cot_end_ids, **thresholds,
  ):
    super().__init__(model, prompt_ids, max_new_tokens, cot_end_ids)
    self.thresholds = thresholds
    ids = prompt_ids.tolist() if torch.is_tensor(prompt_ids) else prompt_ids
    self.index = StartIndex(ids, model.min_copy)

  def update(self, end, generated):
    self.index.extend(generated)

  def candidates(self, next_id):
    return self.index.candidates(next_id)

  def start_positions(self, next_id):
    return (pos for pos, _ in self.candidates(next_id))

  def start_kwargs(self, candidates):
    return None

  def locate(self, next_id):
    candidates = self.candidates(next_id)
    if not candidates:
      return None
    return self.model.locate(
      self.x[:self.visible], candidates, *self.end_features(),
      start_kwargs=self.start_kwargs(candidates), **self.thresholds,
    )

class RightWindowSession(IndexedSession):
  def __init__(
    self, model, prompt_ids, max_new_tokens, cot_end_ids, **thresholds,
  ):
    super().__init__(
      model, prompt_ids, max_new_tokens, cot_end_ids, **thresholds,
    )
    dtype = torch.float64 if self.x.dtype == torch.float64 else torch.float32
    self.prefix = self.x.new_empty(
      (len(self.x) + 1, self.x.size(1)), dtype=dtype,
    )
    self.prefix[0].zero_()

  def update(self, end, generated):
    super().update(end, generated)
    start = self.visible
    self.prefix[start + 1 : end + 1] = (
      self.x[start:end].cumsum(0, dtype=self.prefix.dtype) + self.prefix[start]
    )


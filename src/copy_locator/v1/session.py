from ..session import BlockCache, Session as BaseSession

class Session(BaseSession):
  def __init__(self, model, prompt_ids, max_new_tokens, cot_end_ids, threshold):
    super().__init__(model, prompt_ids, max_new_tokens, cot_end_ids)
    self.threshold = threshold
    self.start_cache = BlockCache(self.x)

  def update(self, end, generated):
    self.start_cache.update(self.visible, end)

  def locate(self, next_id):
    return self.model.locate(
      self.x[:self.visible], self.start_cache.summaries(self.visible),
      *self.end_features(), self.threshold,
    )

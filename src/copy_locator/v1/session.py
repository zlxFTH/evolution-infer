from ..session import Session as BaseSession

class Session(BaseSession):
  def __init__(self, model, prompt_ids, max_new_tokens, cot_end_ids, threshold):
    super().__init__(model, prompt_ids, max_new_tokens, cot_end_ids)
    self.threshold = threshold

  def locate(self, next_id):
    x, summaries = self.end_features()
    return self.model.locate(x, summaries, self.threshold)

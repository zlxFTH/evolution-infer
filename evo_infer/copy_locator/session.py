import torch

class CopySession:
  def __init__(self, l_session, r_session, min_copy):
    self.l_session = l_session
    self.r_session = r_session
    self.min_copy = min_copy

  @torch.no_grad()
  def commit(self, ids, hidden):
    self.l_session.commit(ids, hidden)
    self.r_session.commit(ids, hidden)

  def locate(self, next_id):
    left = self.l_session.locate(next_id)
    if left is None:
      return None
    return left, self.r_session.locate(left)

  @torch.no_grad()
  def propose(self, history, next_id, budget):
    if budget < self.min_copy or self.l_session.visible < self.min_copy:
      return []
    span = self.locate(next_id)
    if span is None:
      return []
    left, right = span
    return history[left : min(right, left + budget)]

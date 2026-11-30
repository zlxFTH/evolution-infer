from ..session import IndexedSession

class Session(IndexedSession):
  def candidates(self, next_id):
    return self.index.dense()

  def start_positions(self, next_id):
    return range(self.visible - self.model.min_copy + 1)

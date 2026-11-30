from ..session import RightWindowSession

class Session(RightWindowSession):
  def start_kwargs(self, candidates):
    return {"prefix": self.prefix[:self.visible + 1]}

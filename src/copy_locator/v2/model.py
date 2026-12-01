from ..common import MIN_COPY, CandidateStart, GatedMLP, TwoStageLocator
from .session import Session

class CopyLocator(CandidateStart, TwoStageLocator):
  def __init__(self, d_model=5120, d=512, d_span=None, min_copy=MIN_COPY):
    # Accept d_span for the shared factory API, but keep the V1 end head.
    super().__init__(d_model, d, None, min_copy)
    self.mlp_start = GatedMLP(2 * d + 1, 512)
    self.mlp_no_copy = GatedMLP(d + 2, 256)
    self.register_load_state_dict_pre_hook(self._load_legacy_end)

  def _load_legacy_end(self, module, state, prefix, *args):
    for key in self.end_head.state_dict():
      old = prefix + key
      if old in state:
        state[prefix + "end_head." + key] = state.pop(old)

  def new_session(
    self, prompt_ids, max_new_tokens, *, cot_end_ids=(), min_start_prob=None,
  ):
    return Session(
      self, prompt_ids, max_new_tokens, cot_end_ids,
      min_start_prob=min_start_prob,
    )

from dataclasses import replace

from torch import nn

from ..dspark import model as ds_model
from ..l_locator import attn as l_attn
from ..r_locator import gdn as r_gdn
from . import router as mix_router

class Mix(nn.Module):
  def __init__(self, params):
    super().__init__()
    self.params = params
    self.draft = ds_model.Model(self.params)
    l_cfg = replace(
      params.l_locator, start_threshold=params.mix.start_threshold,
    )
    start_params = replace(params, l_locator=l_cfg)
    self.router = mix_router.CopyConfHead()
    self.start = l_attn.LLocator(start_params)
    self.end = r_gdn.RLocator(self.params)

  def load_components(self, dspark, start, end, router=None):
    pairs = (
      (self.draft, dspark),
      (self.start, start),
      (self.end, end),
      (self.router, router),
    )
    for mod, state in pairs:
      if state is not None:
        mod.load_state_dict(state)
    return self

  def prepare(self):
    self.draft.prepare()
    self.start.prepare()
    self.end.prepare()

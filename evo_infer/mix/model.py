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
    self.start = l_attn.LLocator(start_params)
    self.end = r_gdn.RLocator(self.params)

  def load_components(self, dspark, start, end, router):
    self.router = mix_router.JointSurvSetTF(
      self.params.dspark.normal_size, router,
    ).float()
    for name, mod, state in (
      ("dspark", self.draft, dspark),
      ("start", self.start, start),
      ("end", self.end, end),
      ("router", self.router, router),
    ):
      assert state is not None, f"missing mix checkpoint: {name}"
      mod.load_state_dict(state)

  def prepare(self):
    self.draft.prepare()
    self.start.prepare()
    self.end.prepare()

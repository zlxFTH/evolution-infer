from ..mix.model import MixConfig, MixDraft

class DSparkModel(MixDraft):
  def __init__(self, params):
    d, m, s = params.dspark, params.model, params.spec
    cfg = MixConfig(
      block_size=d.block_size,
      num_draft_layers=d.num_layers,
      hidden_size=m.hidden_size,
      dim=d.draft_dim,
      num_heads=d.num_heads,
      markov_rank=d.markov_rank,
      markov_type=d.markov_type,
      vocab_size=m.vocab_size,
      hidden_layers=s.hidden_layers,
    )
    super().__init__(cfg)
    self.params = params

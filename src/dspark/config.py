from dataclasses import dataclass

HIDDEN_LAYERS = (3, 19, 47, 63)

@dataclass(slots=True)
class DSparkConfig:
  block_size: int = 8
  num_layers: int = 2
  hidden_size: int = 5120
  draft_dim: int = 512
  num_heads: int = 8
  markov_rank: int = 128
  vocab_size: int = 248320
  hidden_layers: tuple[int, ...] = HIDDEN_LAYERS
  loss_decay_gamma: float = 4.0
  tv_weight: float = 1.0
  conf_weight: float = 1.0

from dataclasses import dataclass, field

import torch

@dataclass
class Runtime:
  device        : torch.device = torch.device('cuda')
  max_gen_tokens: int          = 16384
  max_tot_tokens: int          = 16384
  dtype         : torch.dtype  = torch.bfloat16
  temperature   : float        = 0.0

  def __post_init__(self):
    self.device = torch.device(self.device)
    assert self.temperature >= 0.0

@dataclass
class Scheduler:
  max_num_seqs          : int = 16
  max_num_batched_tokens: int = 4096

SPEC_MODES = (
  'none', 'dspark', 'ngram', 'copygen', 'copy_locator',
  'copygen+dspark', 'copy_locator+dspark', 'mix',
)

@dataclass
class Spec:
  mode         : str             = 'none'
  locator_dim  : int             = 512
  min_copy     : int             = 5
  hidden_layers: tuple[int, ...] = (3, 19, 47, 63)
  copygen_ckpt : str | None      = None
  l_ckpt       : str | None      = None
  r_ckpt       : str | None      = None
  dspark_ckpt  : str | None      = None
  mix_ckpt     : str | None      = None
  ngram_size   : int             = 4
  ngram_draft  : int             = 16

  def __post_init__(self):
    assert isinstance(self.mode, str) and self.mode in SPEC_MODES

@dataclass
class CopyGen:
  min_match        : int   = 5
  max_candidates   : int   = 8
  dropout          : float = 0.1
  trigger_threshold: float = 0.5
  verify_cost_ratio: float = 0.05

@dataclass
class LLocator:
  n_heads          : int   = 8
  n_layers         : int   = 2
  right_window     : int   = 64
  start_threshold  : float = 0.5
  verify_cost_ratio: float = 0.05
  replay_cost      : float = 1.0
  label_batch_size : int   = 16

@dataclass
class RLocator:
  n_heads          : int   = 4
  scan_chunk       : int   = 64
  stop_threshold   : float = 0.5
  verify_cost_ratio: float = 0.05
  label_batch_size : int   = 16

@dataclass
class DSpark:
  block_size       : int   = 8
  prefix_window    : int   = 64
  num_layers       : int   = 4
  num_heads        : int   = 16
  num_kv_heads     : int   = 4
  head_dim         : int   = 128
  head_hidden      : int   = 512
  markov_rank      : int   = 128
  loss_decay_gamma : float = 4.0
  tv_weight        : float = 1.0
  conf_weight      : float = 1.0
  prefix_weight    : float = 1.0
  verify_weight    : float = 1.0
  verify_cost_ratio: float = 0.05
  replay_cost      : float = 1.0

@dataclass
class Mix:
  top_r            : int   = 8
  scan_chunk       : int   = 64
  early_stop_eps   : float = 1e-3
  branch_threshold : float = 0.8
  verify_cost_ratio: float = 0.05
  end_cost_ratio   : float = 0.0023
  replay_cost      : float = 1.0

@dataclass
class Cache:
  block_size            : int   = 256
  gpu_memory_utilization: float = 0.9

@dataclass
class Model:
  hidden_size        : int   = 5120
  intermediate_size  : int   = 17408
  rms_norm_eps       : float = 1e-6
  max_positions      : int   = 262144
  base               : float = 10000000.0
  rotary_dim         : int   = 64
  num_heads          : int   = 24
  num_kv_heads       : int   = 4
  head_dim           : int   = 256
  linear_num_kernel  : int   = 4
  linear_num_kq_heads: int   = 16
  linear_num_v_heads : int   = 48
  linear_head_dim    : int   = 128
  block              : int   = 4
  vocab_size         : int                   = 248320
  eos_token_id       : int | tuple[int, ...] = (248046, 248044)
  num_hidden_layers  : int                   = 64

  @property
  def qk_dim(self):
    return self.linear_num_kq_heads * self.linear_head_dim

  @property
  def v_dim(self):
    return self.linear_num_v_heads * self.linear_head_dim

  @property
  def conv_dim(self):
    return self.qk_dim * 2 + self.v_dim

  @property
  def kv_shape(self):
    return (self.num_kv_heads, self.head_dim)

  @property
  def conv_shape(self):
    return (self.linear_num_kernel - 1, self.conv_dim)

  @property
  def recur_shape(self):
    return (self.linear_num_v_heads, self.linear_head_dim, self.linear_head_dim)

  def is_eos(self, tok):
    eos = self.eos_token_id
    return tok in eos if isinstance(eos, tuple) else tok == eos

@dataclass
class Params:
  runtime  : Runtime   = field(default_factory=Runtime)
  scheduler: Scheduler = field(default_factory=Scheduler)
  cache    : Cache     = field(default_factory=Cache)
  model    : Model     = field(default_factory=Model)
  spec     : Spec      = field(default_factory=Spec)
  copygen  : CopyGen   = field(default_factory=CopyGen)
  l_locator: LLocator  = field(default_factory=LLocator)
  r_locator: RLocator  = field(default_factory=RLocator)
  dspark   : DSpark    = field(default_factory=DSpark)
  mix      : Mix       = field(default_factory=Mix)

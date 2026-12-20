from dataclasses import dataclass, field

import torch

RMS_NORM_EPS = 1e-6

@dataclass
class Runtime:
  device        : torch.device = torch.device('cuda')
  max_tot_tokens: int          = 16384
  dtype         : torch.dtype  = torch.bfloat16
  temperature   : float        = 0.0

  def __post_init__(self):
    self.device = torch.device(self.device)
    assert self.temperature >= 0.0

@dataclass
class Scheduler:
  max_seqs: int = 16

SPEC_MODES = (
  'none', 'dspark', 'copygen', 'copy_locator',
  'copy_locator+dspark', 'mix',
)

@dataclass
class Spec:
  mode           : str        = 'none'
  locator_dim    : int        = 512
  min_copy       : int        = 5
  # Post-cache profile (40b, B=16, ctx=2048, 41.97 ms decode baseline).
  verify_cost    : float      = 0.00108
  undo_cost      : float      = 0.04
  r_act          : float      = 0.03725
  r_marg         : float      = 0.00228
  copygen_ckpt   : str | None = None
  l_ckpt         : str | None = None
  r_ckpt         : str | None = None
  dspark_ckpt    : str | None = None
  router_ckpt    : str | None = None
  eager_cost     : float      = 0.06913
  max_batch_draft: int        = 0

  def __post_init__(self):
    assert isinstance(self.mode, str) and self.mode in SPEC_MODES

@dataclass
class CopyGen:
  max_candidates   : int   = 8
  trigger_threshold: float = 0.85

@dataclass
class LLocator:
  num_heads      : int   = 8
  num_layers     : int   = 2
  right_window   : int   = 64
  start_threshold: float = 0.5

@dataclass
class RLocator:
  num_heads     : int   = 4
  scan_chunk    : int   = 64
  stop_threshold: float = 0.3

  def __post_init__(self):
    assert self.scan_chunk >= 2
    assert 0.0 < self.stop_threshold < 1.0

@dataclass
class DSpark:
  normal_size : int = 8
  mix_size    : int = 64
  num_layers  : int = 4
  num_heads   : int = 16
  num_kv_heads: int = 4
  head_dim    : int = 128
  head_hidden   : int  = 512
  markov_rank   : int  = 128
  use_cuda_graph: bool = True

# Reverted after 55_m2_test_dspark regressed vs uniform 0.30.
DEFAULT_STOP_BY_BATCH = (0.30,)

@dataclass
class Mix:
  top_k          : int               = 4
  start_threshold: float             = 0.12
  stop_by_batch  : tuple[float, ...] = DEFAULT_STOP_BY_BATCH

  def __post_init__(self):
    assert self.top_k > 0 and len(self.stop_by_batch) > 0
    assert all(0.0 < th < 1.0 for th in self.stop_by_batch)

@dataclass
class Cache:
  block_size            : int   = 256
  gpu_memory_utilization: float = 0.9

@dataclass
class Model:
  hidden_size        : int   = 5120
  intermediate_size  : int   = 17408
  rms_norm_eps       : float = RMS_NORM_EPS
  base               : float = 10000000.0
  rotary_dim         : int   = 64
  num_heads          : int   = 24
  num_kv_heads       : int   = 4
  head_dim           : int   = 256
  num_linear_kernel  : int   = 4
  num_linear_kq_heads: int   = 16
  num_linear_v_heads : int   = 48
  linear_head_dim    : int   = 128
  size_layer_group   : int   = 4

  vocab_size            : int                   = 248320
  eos_token_id          : int | tuple[int, ...] = (248046, 248044)
  num_layers            : int                   = 64
  selected_hidden_layers: tuple[int, ...]       = (3, 19, 47, 63)

  def is_full(self, layer_id):
    return (layer_id + 1) % self.size_layer_group == 0

  @property
  def num_full_layers(self):
    return self.num_layers // self.size_layer_group

  @property
  def num_gdn_layers(self):
    return self.num_layers - self.num_full_layers

  @property
  def qk_dim(self):
    return self.num_linear_kq_heads * self.linear_head_dim

  @property
  def v_dim(self):
    return self.num_linear_v_heads * self.linear_head_dim

  @property
  def conv_dim(self):
    return self.qk_dim * 2 + self.v_dim

  @property
  def kv_shape(self):
    return (self.num_kv_heads, self.head_dim)

  @property
  def conv_shape(self):
    return (self.num_linear_kernel - 1, self.conv_dim)

  @property
  def recur_shape(self):
    return (self.num_linear_v_heads, self.linear_head_dim, self.linear_head_dim)

  def is_eos(self, token):
    eos = self.eos_token_id
    return token in eos if isinstance(eos, tuple) else token == eos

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

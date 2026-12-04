from dataclasses import dataclass, field

import torch

@dataclass
class Runtime:
  device    : str = "cuda"
  max_tokens: int = 16384
  dtype     : torch.dtype = torch.bfloat16

@dataclass
class Scheduler:
  max_num_seqs          : int = 16
  max_num_batched_tokens: int = 4096

@dataclass
class Cache:
  block_size            : int   = 256
  gpu_memory_utilization: float = 0.9

@dataclass
class Params:
  runtime  : Runtime   = field(default_factory=Runtime)
  scheduler: Scheduler = field(default_factory=Scheduler)
  cache    : Cache     = field(default_factory=Cache)

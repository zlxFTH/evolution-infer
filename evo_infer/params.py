from dataclasses import dataclass

@dataclass
class Runtime:
  device    : str = "cuda"
  max_tokens: int = 16384

@dataclass
class Scheduler:
  max_num_seqs          : int = 16
  max_num_batched_tokens: int = 4096

@dataclass
class Cache:
  block_size            : int   = 256
  gpu_memory_utilization: float = 0.9

runtime   = Runtime()
scheduler = Scheduler()
cache     = Cache()

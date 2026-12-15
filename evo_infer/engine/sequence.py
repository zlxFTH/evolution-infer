from enum import Enum, auto
from itertools import count

class SequenceStatus(Enum):
  PENDING_PREFILL = auto()
  PENDING_DECODE  = auto()
  DONE            = auto()

class Sequence:
  _ids = count()

  def __init__(self, tokens, max_gen_tokens):
    self.id                   = next(self._ids)
    self.tokens               = list(tokens)
    self.max_gen_tokens       = max_gen_tokens
    self.status               = SequenceStatus.PENDING_PREFILL
    self.num_prompt_tokens    = len(self.tokens)
    self.num_cached_tokens    = 0
    self.num_scheduled_tokens = 0
    self.block_table          = []
    self.gdn                  = None

  @property
  def num_tokens(self):
    return len(self.tokens)

  @property
  def num_gen_tokens(self):
    return self.num_tokens - self.num_prompt_tokens

  @property
  def gen_tokens(self):
    return self.tokens[self.num_prompt_tokens :]

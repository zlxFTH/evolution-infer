from enum import Enum, auto
from itertools import count

from ..params import Params

class SequenceStatus(Enum):
  WAITING  = auto()
  RUNNING  = auto()
  FINISHED = auto()

class Sequence:
  _ids = count()

  def __init__(self, token_ids, max_gen_tokens, params=None):
    self.params                 = params or Params()
    self.seq_id                 = next(self._ids)
    self.token_ids              = list(token_ids)
    self.max_gen_tokens         = max_gen_tokens
    self.status                 = SequenceStatus.WAITING
    self.num_prompt_tokens      = len(self.token_ids)
    self.num_cached_tokens      = 0
    self.num_scheduled_tokens   = 0
    self.block_table             = []
    self.gdn_id                 = -1
    self.is_prefill             = True

  @property
  def num_tokens(self):
    return len(self.token_ids)

  @property
  def num_gen_tokens(self):
    return self.num_tokens - self.num_prompt_tokens

  @property
  def gen_token_ids(self):
    return self.token_ids[self.num_prompt_tokens:]

  @property
  def num_blocks(self):
    block_size = self.params.cache.block_size
    return (self.num_tokens + block_size - 1) // block_size

  def append_token(self, tok):
    self.token_ids.append(tok)

  def append_tokens(self, toks):
    self.token_ids.extend(toks)

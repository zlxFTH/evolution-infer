import torch

from ..ops.attention.kv_store import store_kvcache
from ..ops.attention.paged_attn import PagedContext

class KVCache:
  def __init__(self, num_blocks, model):
    params = model.params
    d      = params.dspark
    w      = model.src_encoder.out_norm.weight
    shape  = (num_blocks, params.cache.block_size, d.num_kv_heads, d.head_dim)

    self.k = [w.new_empty(shape) for _ in range(d.num_layers)]
    self.v = [w.new_empty(shape) for _ in range(d.num_layers)]

# hiddens: tuple[(total, d_model)] * 4, pos/kv_slots: (total,)
@torch.no_grad()
def commit(model, cache, hiddens, pos, kv_slots):
  new_kvs = model.encode(hiddens, pos)
  for i, (k_new, v_new) in enumerate(new_kvs):
    store_kvcache(k_new, v_new, cache.k[i], cache.v[i], kv_slots)

def build_paged_ctx(block_tables, kv_lens, q_lens, device):
  q_offsets = [0]
  for q_len in q_lens:
    q_offsets.append(q_offsets[-1] + q_len)
  return PagedContext(
    q_offsets, list(kv_lens), list(block_tables),
    torch.tensor(q_offsets, dtype=torch.int32, device=device),
  )

class Session:
  def __init__(self, model, len_prompt, max_new_tokens):
    self.model      = model
    self.t          = 0

    block_size      = model.params.cache.block_size
    size            = len_prompt + max_new_tokens
    num_blocks      = max(1, (size + block_size - 1) // block_size)
    
    self.cache       = KVCache(num_blocks, model)
    self.block_table = list(range(num_blocks))

  @torch.no_grad()
  def commit(self, hiddens):
    beg   = self.t
    end   = beg + len(hiddens[0])
    dev   = hiddens[0].device
    pos   = torch.arange(beg, end, dtype=torch.long, device=dev)
    commit(self.model, self.cache, hiddens, pos, pos)
    self.t = end

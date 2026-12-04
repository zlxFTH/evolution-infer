import torch
from torch import nn

from ..cache.batch_cache import BatchContext, PagedCache
from ..cache.cache import Cache
from ..decode.tree import build_tree_mask, build_tree_conv_idx
from . import constant
from .attention import Attention
from .linear_attention import LinearAttention
from .load import load_model
from .mlp import MLP
from .norm import RMSNorm

class DecoderBlock(nn.Module):
  def __init__(self, id: int):
    super().__init__()

    self.is_full = (id % constant.block == 3)
    if self.is_full:
      self.self_attn = Attention(id)
    else:
      self.linear_attn = LinearAttention(id)

    self.mlp = MLP()
    self.input_layernorm = RMSNorm(constant.hidden_size)
    self.post_attention_layernorm = RMSNorm(constant.hidden_size)

  def forward(
    self, positions: torch.Tensor, x: torch.Tensor,
    cache: Cache | PagedCache | None, *, tree_parents: list[int] | None = None,
    tree_mask: torch.Tensor | None = None,
    tree_conv_idx: torch.Tensor | None = None,
    batch_ctx: BatchContext | None = None,
  ):
    res = x
    x = self.input_layernorm(x)
    if self.is_full:
      x = self.self_attn(
        positions, x, cache, tree_mask=tree_mask, batch_ctx=batch_ctx,
      )
    else:
      x = self.linear_attn(
        x, cache, tree_parents=tree_parents, tree_conv_idx=tree_conv_idx,
        batch_ctx=batch_ctx,
      )
    x = res + x

    res = x
    x = self.post_attention_layernorm(x)
    x = self.mlp(x)
    x = res + x

    return x

class Model(nn.Module):
  def __init__(self):
    super().__init__()
    self.embed_tokens = nn.Embedding(
      constant.vocab_size, constant.hidden_size,
    )
    self.layers = nn.ModuleList(
      [DecoderBlock(i) for i in range(constant.num_hidden_layers)],
    )
    self.norm = RMSNorm(constant.hidden_size)

  def forward(
    self, positions: torch.Tensor, input_ids: torch.Tensor,
    cache: Cache | PagedCache | None, *, hidden_layers: tuple[int, ...] = (),
    tree_parents: list[int] | None = None,
    batch_ctx: BatchContext | None = None,
  ):
    x = self.embed_tokens(input_ids)
    tree_mask = tree_conv_idx = None
    if batch_ctx is None and tree_parents is not None:
      prefix_len = cache.seq_len if cache is not None else 0
      tree_mask = build_tree_mask(tree_parents, prefix_len, x.device)
      tree_conv_idx = build_tree_conv_idx(
        tree_parents, constant.linear_num_kernel - 1, x.device,
      )
    selected = {}
    for i, layer in enumerate(self.layers):
      x = layer(
        positions, x, cache, tree_parents=tree_parents,
        tree_mask=tree_mask, tree_conv_idx=tree_conv_idx, batch_ctx=batch_ctx,
      )
      if i in hidden_layers:
        selected[i] = x
    if cache is not None and batch_ctx is None and tree_parents is None:
      cache.seq_len += input_ids.shape[0]
    x = self.norm(x)
    return (
      (x, tuple(selected[i] for i in hidden_layers)) if hidden_layers else x
    )

class QwenForCausalLM(nn.Module):
  def __init__(self, *, chunked_gdn: bool = False):
    super().__init__()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
      self.model = Model()
      self.lm_head = nn.Linear(
        constant.hidden_size, constant.vocab_size, bias=False,
      )
    finally:
      torch.set_default_dtype(prev)
    if chunked_gdn:
      for m in self.model.modules():
        if isinstance(m, LinearAttention):
          m.chunked_gdn = True
    self.eval()

  @classmethod
  def from_pretrained(
    cls, path: str, device: str = 'cuda', chunked_gdn: bool = False,
  ):
    with torch.device(device):
      model = cls(chunked_gdn=chunked_gdn)
    load_model(model, str(path))
    return model

  def forward(
    self, positions: torch.Tensor, input_ids: torch.Tensor,
    cache: Cache | PagedCache | None, *, return_hidden: bool = False,
    logits_to_keep: int = 0, hidden_layers: tuple[int, ...] = (),
    tree_parents: list[int] | None = None,
    batch_ctx: BatchContext | None = None,
  ):
    hidden = self.model(
      positions, input_ids, cache,
      hidden_layers=hidden_layers, tree_parents=tree_parents,
      batch_ctx=batch_ctx,
    )
    if hidden_layers:
      hidden, selected = hidden
    if batch_ctx is not None and logits_to_keep == 1:
      last = [end - 1 for end in batch_ctx.cu_seqlens_q[1:]]
      logits = self.lm_head(hidden[last])
    else:
      logits = self.lm_head(
        hidden[-logits_to_keep:] if logits_to_keep else hidden,
      )
    if hidden_layers and return_hidden:
      return logits, hidden, selected
    if hidden_layers:
      return logits, selected
    return (logits, hidden) if return_hidden else logits

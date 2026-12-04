import torch
from torch import nn

from ..cache.batch_cache import BatchContext, PagedCache
from ..cache.cache import Cache
from ..decode.tree import build_tree_mask, build_tree_conv_idx
from ..params import Model
from .attention import Attention
from .linear_attention import LinearAttention
from .load import load_model
from .mlp import MLP
from .norm import RMSNorm

class DecoderBlock(nn.Module):
  def __init__(self, id: int, cfg: Model | None = None):
    super().__init__()

    self.cfg = cfg or Model()
    self.is_full = (id % self.cfg.block == 3)
    if self.is_full:
      self.self_attn = Attention(id, self.cfg)
    else:
      self.linear_attn = LinearAttention(id, self.cfg)

    self.mlp = MLP(self.cfg)
    self.input_layernorm = RMSNorm(self.cfg.hidden_size, self.cfg.rms_norm_eps)
    self.post_attention_layernorm = RMSNorm(
      self.cfg.hidden_size, self.cfg.rms_norm_eps,
    )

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

class QwenModel(nn.Module):
  def __init__(self, cfg: Model | None = None):
    super().__init__()
    self.cfg = cfg or Model()
    self.embed_tokens = nn.Embedding(
      self.cfg.vocab_size, self.cfg.hidden_size,
    )
    self.layers = nn.ModuleList(
      [DecoderBlock(i, self.cfg) for i in range(self.cfg.num_hidden_layers)],
    )
    self.norm = RMSNorm(self.cfg.hidden_size, self.cfg.rms_norm_eps)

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
        tree_parents, self.cfg.linear_num_kernel - 1, x.device,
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
  def __init__(self, cfg: Model | None = None, *, chunked_gdn: bool = False):
    super().__init__()
    self.cfg = cfg or Model()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
      self.model = QwenModel(self.cfg)
      self.lm_head = nn.Linear(
        self.cfg.hidden_size, self.cfg.vocab_size, bias=False,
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
    cfg: Model | None = None,
  ):
    with torch.device(device):
      model = cls(cfg, chunked_gdn=chunked_gdn)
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

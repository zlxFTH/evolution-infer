import torch
import torch.nn.functional as F
from torch import nn

from infer.model.norm import RMSNorm

from .config import DSparkConfig

class HiddenFusion(nn.Module):
  def __init__(self, d_model: int, draft_dim: int, num_layers: int):
    super().__init__()
    self.norms = nn.ModuleList(RMSNorm(d_model) for _ in range(num_layers))
    self.projs = nn.ModuleList(
      nn.Linear(d_model, draft_dim, bias=False) for _ in range(num_layers)
    )
    self.out_norm = RMSNorm(draft_dim)

  def forward(self, hiddens):
    fused = sum(
      proj(norm(hidden).to(proj.weight.dtype))
      for hidden, norm, proj in zip(hiddens, self.norms, self.projs)
    )
    return self.out_norm(fused)

class DraftBlock(nn.Module):
  def __init__(self, draft_dim: int, num_heads: int):
    super().__init__()
    self.num_heads = num_heads
    self.attn_norm = RMSNorm(draft_dim)
    self.qkv = nn.Linear(draft_dim, 3 * draft_dim, bias=False)
    self.attn_out = nn.Linear(draft_dim, draft_dim, bias=False)
    self.mlp_norm = RMSNorm(draft_dim)
    # Each SwiGLU branch uses the model width to keep the blocks lightweight.
    self.gate_up = nn.Linear(draft_dim, 2 * draft_dim, bias=False)
    self.down = nn.Linear(draft_dim, draft_dim, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    b, length, d = x.shape
    qkv = self.qkv(self.attn_norm(x)).view(b, length, 3, self.num_heads, -1)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    x = x + self.attn_out(attn.transpose(1, 2).reshape(b, length, d))
    gate, up = self.gate_up(self.mlp_norm(x)).chunk(2, dim=-1)
    return x + self.down(F.silu(gate) * up)

class ParallelBackbone(nn.Module):
  def __init__(self, cfg: DSparkConfig):
    super().__init__()
    self.pos_emb = nn.Parameter(torch.empty(cfg.block_size, cfg.draft_dim))
    nn.init.normal_(self.pos_emb, std=cfg.draft_dim ** -0.5)
    self.fusion = HiddenFusion(
      cfg.hidden_size, cfg.draft_dim, len(cfg.hidden_layers),
    )
    self.layers = nn.Sequential(*(
      DraftBlock(cfg.draft_dim, cfg.num_heads) for _ in range(cfg.num_layers)
    ))

  def forward(self, anchor_hiddens, anchor_emb):
    context = self.fusion(anchor_hiddens) + anchor_emb
    return self.layers(context[:, None, :] + self.pos_emb)

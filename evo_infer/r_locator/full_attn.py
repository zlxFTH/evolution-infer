import torch
from torch import nn
import torch.nn.functional as F

from ..model.mlp import GatedMLP
from ..model.norm import RMSNorm
from ..ops.rope import apply_interleaved_rope
from .encoder import MIN_COPY, FeatureEncoder, Anchors

DEFAULT_WINDOW = 512
TRAIN_WINDOWS = (32, 64, 128, 256, 512)
N_HEADS = 8

class FullAttnBlock(nn.Module):
  def __init__(self, d, n_heads):
    super().__init__()
    self.n_heads = n_heads
    self.head_dim = d // n_heads
    self.norm = RMSNorm(d)
    self.q_proj = nn.Linear(d, d, bias=False)
    self.k_proj = nn.Linear(d, d, bias=False)
    self.v_proj = nn.Linear(d, d, bias=False)
    self.o_proj = nn.Linear(d, d, bias=False)
    self.ffn = GatedMLP(d, d * 2, d)

  def forward(self, states, valid_mask):
    b, s, d = states.shape
    h, hd = self.n_heads, self.head_dim
    x = self.norm(states)
    pos = torch.arange(s, device=states.device)[None, :, None]
    q = self.q_proj(x).view(b, s, h, hd)
    k = self.k_proj(x).view(b, s, h, hd)
    v = self.v_proj(x).view(b, s, h, hd).transpose(1, 2)
    q = apply_interleaved_rope(q, pos).transpose(1, 2)
    k = apply_interleaved_rope(k, pos).transpose(1, 2)
    if valid_mask.all():
      attn_mask = None
    else:
      attn_mask = valid_mask[:, None, None, :]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    out = out.transpose(1, 2).reshape(b, s, d)
    states = states + self.o_proj(out)
    return states + self.ffn(states)

class FullAttnRLocator(FeatureEncoder):
  use_query_encoder = True
  anchor_batch_size = 16
  end_cost_ratio = 0.0023

  def __init__(
    self, d_model=5120, d=512, min_copy=MIN_COPY, window=DEFAULT_WINDOW,
    train_windows=TRAIN_WINDOWS, n_heads=N_HEADS,
  ):
    super().__init__(d_model, d)
    while n_heads > 1 and (d % n_heads or (d // n_heads) % 2):
      n_heads //= 2
    assert window >= min_copy
    self.d = d
    self.n_heads = n_heads
    self.min_copy = min_copy
    self.window = window
    kept = (w for w in train_windows if min_copy <= w <= window)
    self.train_windows = tuple(kept) or (window,)
    self.query_encoder = FeatureEncoder(d_model, d)
    self.x_eos = nn.Parameter(torch.zeros(d))
    self.block = FullAttnBlock(d, n_heads)
    self.stop_head = GatedMLP(d, d, 1)
    self.overflow_head = GatedMLP(d, d, 1)

  def encode_query(self, hidden):
    return self.query_encoder(hidden)

  def prepare_eval(self, x):
    return None

  def new_session(self, prompt_ids, max_new_tokens):
    return FullAttnRSession(self, prompt_ids, max_new_tokens)

  def forward_window(self, x, visible, left, *, q=None, windows=None):
    b = len(visible)
    if b == 0:
      return x.new_empty((0, 0)), visible, visible > 0
    q = x[visible - 1] if q is None else q
    if windows is None:
      w = visible.new_full((b,), self.window)
    else:
      w = torch.as_tensor(windows, dtype=torch.long, device=x.device)
      w = w.expand(b)
    span = visible - left
    m = torch.minimum(span, w)
    has_overflow = span > w
    m_max = int(m.max().item())
    offs = torch.arange(m_max + 1, device=x.device)
    pos = left[:, None] + offs[None, :]
    tok_valid = offs[None, :] <= m[:, None]
    is_eos = tok_valid & (pos == visible[:, None])
    safe_pos = pos.minimum(visible[:, None] - 1).clamp_min(0)
    seq_x = x[safe_pos]
    eos = self.x_eos.to(seq_x.dtype)
    seq_x = torch.where(is_eos[..., None], eos, seq_x)
    seq_x = seq_x.masked_fill(~tok_valid[..., None], 0)
    states = torch.cat((q.to(seq_x.dtype)[:, None, :], seq_x), dim=1)
    valid_mask = torch.cat((tok_valid.new_ones((b, 1)), tok_valid), dim=1)
    out = self.block(states, valid_mask)
    stop_logits = self.stop_head(out[:, 1:]).squeeze(-1)
    stop_valid = (offs[None, :] >= self.min_copy) & tok_valid
    stop_logits = stop_logits.masked_fill(~stop_valid, -torch.inf)
    over_logit = self.overflow_head(out[:, 0])
    over_logit = over_logit.masked_fill(~has_overflow[:, None], -torch.inf)
    return torch.cat((stop_logits, over_logit), dim=1), m, has_overflow

  def predict_end(
    self, x, visible, left, *, cache=None, q=None, window=None,
  ):
    w = self.window if window is None else window
    logits, m, _ = self.forward_window(x, visible, left, q=q, windows=w)
    if self.end_cost_ratio is None or self.end_cost_ratio <= 0:
      pick = logits.argmax(dim=1)
      return left + torch.minimum(pick, m)
    dtype = torch.promote_types(logits.dtype, torch.float32)
    probs = logits.softmax(dim=1, dtype=dtype)
    m_max = logits.size(1) - 2
    survival = probs[:, 1:].flip(1).cumsum(1).flip(1)[:, :m_max]
    lengths = torch.arange(1, m_max + 1, device=x.device)[None, :]
    inside = lengths <= m[:, None]
    exp_acc = 1 + survival.masked_fill(~inside, 0).cumsum(1)
    cost = 1 + self.end_cost_ratio * lengths.to(dtype)
    valid = inside & (lengths >= self.min_copy)
    utility = (exp_acc / cost).masked_fill(~valid, -torch.inf)
    return left + utility.argmax(dim=1) + 1

  @torch.no_grad()
  def locate(self, x, left, *, cache=None, q=None, window=None):
    visible = x.new_tensor([len(x)], dtype=torch.long)
    left_t = x.new_tensor([left], dtype=torch.long)
    end = self.predict_end(
      x, visible, left_t, cache=cache, q=q, window=window,
    )
    return end.item()

  def loss(self, x, anchors, *, q=None, windows=None):
    batch = Anchors(x, anchors)
    visible, left, right = batch.ends()
    if not len(left):
      return {"end": x.new_zeros(())}
    if q is not None and len(q) == len(batch.positive):
      if not batch.positive.all():
        q = q[batch.positive]
    if windows is None and self.training and len(self.train_windows) > 1:
      choices = left.new_tensor(self.train_windows)
      draws = torch.randint(len(choices), (len(left),), device=x.device)
      windows = choices[draws]
    logits, m, _ = self.forward_window(
      x, visible, left, q=q, windows=windows,
    )
    length = right - left
    targets = torch.where(length > m, logits.size(1) - 1, length)
    return {"end": F.cross_entropy(logits, targets, reduction="sum")}

class FullAttnRSession:
  def __init__(self, model, prompt_ids, max_new_tokens):
    self.model = model
    self.prompt_len = len(prompt_ids)
    self.visible = 0
    self.last_q = None
    weight = model.out_norm.weight
    capacity = self.prompt_len + max_new_tokens
    self.x = weight.new_empty((capacity, weight.numel()))

  @torch.no_grad()
  def commit(self, ids, hidden):
    if not len(ids):
      return
    start = self.visible
    end = start + len(ids)
    x = self.model(hidden)
    q = self.model.encode_query([h[-1:] for h in hidden])
    self.x[start:end] = x
    self.visible = end
    self.last_q = q[-1:]

  @torch.no_grad()
  def locate(self, left):
    v = self.visible
    return self.model.locate(self.x[:v], left, q=self.last_q)

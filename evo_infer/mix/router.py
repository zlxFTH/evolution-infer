import math

import torch
from torch import nn
import torch.nn.functional as F

FEATURE_DIM = 12
_HIDDEN_DIM = 64

def _geom_sum(log_t, n):
  den = torch.expm1(log_t)
  zero = den == 0
  ratio = torch.expm1(n * log_t) / den.masked_fill(zero, 1.0)
  return torch.where(zero, n, ratio)

class _SetBlock(nn.Module):
  def __init__(self, dim=_HIDDEN_DIM, n_heads=4, ffn_dim=128):
    super().__init__()
    self.n_heads = n_heads
    self.head_dim = dim // n_heads
    self.scale = self.head_dim ** -0.5
    self.ln1 = nn.LayerNorm(dim)
    self.qkv = nn.Linear(dim, 3 * dim)
    self.proj = nn.Linear(dim, dim)
    self.ln2 = nn.LayerNorm(dim)
    self.ffn = nn.Sequential(
      nn.Linear(dim, ffn_dim),
      nn.GELU(),
      nn.Linear(ffn_dim, dim),
    )

  def forward(self, x, mask):
    b, k, d = x.shape
    h = self.ln1(x)
    qkv = self.qkv(h).view(b, k, 3, self.n_heads, self.head_dim)
    q, kk, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    attn = torch.matmul(q, kk.transpose(-2, -1)) * self.scale
    attn = attn.masked_fill(~mask[:, None, None, :], float("-inf"))
    w = attn.softmax(dim=-1)
    out = torch.matmul(w, v).transpose(1, 2).contiguous().view(b, k, d)
    x = x + self.proj(out)
    return x + self.ffn(self.ln2(x))

class JointSurvSetTF(nn.Module):
  def __init__(self, horizon, state):
    super().__init__()
    dim = _HIDDEN_DIM
    c = state["in_proj.weight"].shape
    d = state["ds_proj.weight"].shape
    if (c, d) == ((dim, FEATURE_DIM), (dim, 1)):
      self.m6 = False
    elif (c, d) == ((dim, 20), (dim, 9)) and horizon == 8:
      self.m6 = True
    else:
      raise ValueError(f"bad router shapes {c}, {d} for horizon {horizon}")
    self.meta_dim = 10 if self.m6 else 6
    self.register_buffer("c_mean", torch.zeros(c[1]))
    self.register_buffer("c_std", torch.ones(c[1]))
    self.register_buffer("d_mean", torch.zeros(d[1]))
    self.register_buffer("d_std", torch.ones(d[1]))
    self.ds_proj = nn.Linear(d[1], dim)
    self.in_proj = nn.Linear(c[1], dim)
    self.blocks = nn.ModuleList([_SetBlock(dim), _SetBlock(dim)])
    self.ln_out = nn.LayerNorm(dim)
    self.ds_head = nn.Linear(dim, horizon)
    self.head = nn.Linear(dim, 3)

  @torch.no_grad()
  def fold_norm(self):
    for proj, mean, std in (
      (self.in_proj, self.c_mean, self.c_std),
      (self.ds_proj, self.d_mean, self.d_std),
    ):
      proj.weight.div_(std)
      proj.bias.sub_(proj.weight.mv(mean))
      mean.zero_()
      std.fill_(1.0)

  def forward(self, packed, bucket):
    draft = bucket.tok_out
    pre = bucket.prob_out
    conf = bucket.step_conf_out
    logits = bucket.logits_out
    b, horizon = draft.shape
    meta, prefix = packed.split((self.meta_dim, horizon), -1)
    score, margin, log_n, lengths, mx, mean, *extra = meta.unbind(-1)
    prefix = prefix.long()
    lens = lengths.long().clamp_max(horizon)

    def shared(a, b):
      return torch.where(a != b, self._steps, horizon).amin(-1)

    lcp = shared(prefix, draft[:, None]).minimum(lens)
    div = lcp < lens
    j = lcp.clamp_max(horizon - 1)
    a = draft.gather(1, j)
    c = prefix.gather(2, j[..., None]).squeeze(-1)
    idx = j[..., None] * logits.size(-1) + torch.stack((a, c), -1)
    pair = logits.view(b, -1).gather(1, idx.flatten(1)).float()
    greedy, copy = pair.view_as(idx).unbind(-1)
    delta = torch.where(div, (greedy - copy).asinh(), 0.0)

    sums = F.pad(pre.cumsum(1, dtype=torch.float64).float(), (1, 0))
    e_ds = sums[:, -1:]
    before = F.pad(pre, (1, 0), value=1.0).gather(1, lcp)
    fields = (
      score, margin, log_n, lcp, div, e_ds.expand_as(lengths),
      sums.gather(1, lcp), before, torch.where(div, conf.gather(1, j), 0.0),
      delta, mx, mean,
    )
    ds = e_ds
    if self.m6:
      votes = shared(prefix[:, :, None], prefix[:, None])
      votes = votes.minimum(lens[:, :, None]).minimum(lens[:, None])
      votes.diagonal(dim1=1, dim2=2).zero_()
      fields += (
        (votes > 0).sum(-1), (votes > lcp[..., None]).sum(-1),
        votes.amax(-1), votes.sum(-1), *extra,
      )
      ds = torch.cat((e_ds, conf), 1)

    x = torch.stack(fields, -1)
    mask = F.pad(lengths > 0, (1, 0), value=True)
    hd = self.ds_proj(ds).unsqueeze(1)
    h = torch.cat((hd, self.in_proj(x)), dim=1)
    for block in self.blocks:
      h = block(h, mask)

    h = self.ln_out(h)
    zd = self.ds_head(h[:, 0])
    zc = self.head(h[:, 1:])
    q, choices = self._curves(zd, zc, lcp, lengths)
    probs = torch.where(lengths[:, :1] > 0, q, pre)
    return torch.cat((draft, probs, choices), 1)

  def _curves(self, zd, zc, lcp, lengths):
    q = zd.sigmoid().cumprod(1)
    surv = F.pad(q, (1, 0), value=1.0)
    prefix = F.pad(q.cumsum(1), (1, 0))
    fail = F.pad((-zd).sigmoid(), (0, 1), value=1.0)

    g, t, pi = zc.unbind(-1)
    mass = surv.gather(1, lcp) * fail.gather(1, lcp) * g.sigmoid()
    log_t = F.logsigmoid(t)
    pi = pi.sigmoid()

    n = lengths - lcp
    gs = _geom_sum(log_t, n)
    last = torch.exp((n - 1).clamp_min(0) * log_t)
    e = prefix.gather(1, lcp) + mass * torch.lerp(gs, n, pi)
    f = mass * (pi + (1.0 - pi) * last)
    f = torch.where(n > 0, f, surv.gather(1, lcp))
    return q, torch.stack((e, f, lcp), -1).flatten(1)

  @torch.inference_mode()
  def prepare(self, runner):
    self.fold_norm()
    params = runner.params
    dev = params.runtime.device
    b = params.scheduler.max_seqs
    k = params.mix.top_k
    sample = next(iter(runner.buckets.values())).logits_out
    horizon, vocab = sample.shape[1:]
    assert vocab <= 1 << 24
    self._steps = torch.arange(horizon, device=dev)
    shape = (b, k, self.meta_dim + horizon)

    self._host = torch.zeros(shape, dtype=torch.float32, pin_memory=True)
    self._rows = self._host.numpy()
    self._input = self._host.to(dev)
    self._graphs = {}

    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    for size, bucket in runner.buckets.items():
      x = self._input[:size]
      graph = torch.cuda.CUDAGraph()
      with torch.cuda.stream(stream):
        bucket.graph.replay()
        self(x, bucket)
      with torch.cuda.graph(graph, stream=stream):
        out = self(x, bucket)
      self._graphs[size] = (graph, out)

  def _route(self, bucket, seqs, groups):
    b, h = bucket.tok_out.shape
    rows = self._rows[:b]
    rows.fill(0)

    for i, items in groups.items():
      tokens = seqs[i].tokens
      first = items[0][2]
      second = items[1][2] if len(items) > 1 else first

      for j, (start, n, score, *stats) in enumerate(items):
        rival = second if j == 0 else first
        size = min(n, h)
        rows[i, j, :self.meta_dim + size] = (
          score, score - rival, math.log1p(n), n, *stats,
          *tokens[start:start + size],
        )

    self._input[:b].copy_(self._host[:b], non_blocking=True)
    graph, output = self._graphs[b]
    graph.replay()
    return output

  def online(self, bucket, seqs, groups):
    h = bucket.tok_out.size(1)
    if groups:
      packet = self._route(bucket, seqs, groups)
    else:
      packet = torch.cat((bucket.tok_out, bucket.prob_out), 1)
    # H token IDs, H survivals, then (E, F, LCP) per routed Copy.
    result = packet[:len(seqs)].tolist()
    drafts = [list(map(int, row[:h])) for row in result]
    probs = [row[h:2 * h] for row in result]

    options = {}
    for i, items in groups.items():
      row = result[i]
      off = 2 * h
      choices = []
      for start, n, *_ in items:
        lcp = int(row[off + 2])
        choices.append((start, n, row[off], row[off + 1], lcp))
        off += 3
      options[i] = choices
    return drafts, probs, options

def common_prefix_len(a, b):
  lim = min(len(a), len(b))
  for i in range(lim):
    if a[i] != b[i]:
      return i
  return lim

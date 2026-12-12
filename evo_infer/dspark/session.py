import torch
import torch.nn.functional as F

class DSparkSession:
  def __init__(self, model, prompt_len, max_new_tokens):
    self.model = model
    self.t     = 0

    cfg      = model.params.dspark
    weight   = model.backbone.fusion.out_norm.weight
    capacity = prompt_len + max_new_tokens
    shape    = (capacity, cfg.num_heads, cfg.draft_dim // cfg.num_heads)
    self.k   = [weight.new_empty(shape) for _ in range(cfg.num_layers)]
    self.v   = [weight.new_empty(shape) for _ in range(cfg.num_layers)]

  @torch.no_grad()
  def commit(self, hiddens, start_pos):
    size = len(hiddens[0])
    if not size:
      return
    end_pos   = start_pos + size
    positions = torch.arange(start_pos, end_pos, device=self.k[0].device)
    new_kvs   = self.model.encode_context(hiddens, positions)
    for i, (k_new, v_new) in enumerate(new_kvs):
      self.k[i][start_pos : end_pos] = k_new
      self.v[i][start_pos : end_pos] = v_new
    self.t = end_pos

@torch.no_grad()
def commit_dspark_batch(model, sessions, starts, hidden, spans):
  dev = sessions[0].k[0].device
  pos = torch.tensor(
    [
      p for start, (s, e) in zip(starts, spans)
      for p in range(start, start + e - s)
    ],
    dtype=torch.long, device=dev,
  )
  new_kvs = model.encode_context(hidden, pos)
  for sess, start, (s, e) in zip(sessions, starts, spans):
    end = start + e - s
    for layer, (k_all, v_all) in enumerate(new_kvs):
      sess.k[layer][start : end] = k_all[s : e]
      sess.v[layer][start : end] = v_all[s : e]
    sess.t = end

def pad_sessions(d_sessions, seqs):
  lens   = [s.t for s in d_sessions]
  c_max  = max(lens)
  layers = len(d_sessions[0].k)

  def pad(layer, attr):
    return torch.stack([
      F.pad(getattr(s, attr)[layer][: s.t], (0, 0, 0, 0, 0, c_max - s.t))
      for s in d_sessions
    ])

  padded   = tuple((pad(i, 'k'), pad(i, 'v')) for i in range(layers))
  device   = padded[0][0].device
  ctx_lens = torch.tensor(lens, dtype=torch.long, device=device)
  anchors  = torch.tensor([seq.token_ids[-1] for seq in seqs], device=device)
  return padded, ctx_lens, anchors

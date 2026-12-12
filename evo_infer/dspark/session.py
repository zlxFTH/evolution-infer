import torch
import torch.nn.functional as F

class DSparkSession:
  def __init__(self, model, prompt_len, max_new_tokens):
    self.model = model
    self.t     = 0

    cfg      = model.params.dspark
    weight   = model.fusion.out_norm.weight
    capacity = prompt_len + max_new_tokens
    shape    = (capacity, cfg.num_kv_heads, cfg.head_dim)
    self.k   = [weight.new_empty(shape) for _ in range(cfg.num_layers)]
    self.v   = [weight.new_empty(shape) for _ in range(cfg.num_layers)]

  @torch.no_grad()
  def commit(self, hiddens):
    size = len(hiddens[0])
    if not size:
      return
    start     = self.t
    end       = start + size
    positions = torch.arange(start, end, device=self.k[0].device)
    new_kvs   = self.model.encode_context(hiddens, positions)
    for i, (k_new, v_new) in enumerate(new_kvs):
      self.k[i][start : end] = k_new
      self.v[i][start : end] = v_new
    self.t = end

@torch.no_grad()
def commit_dspark_batch(model, sessions, hidden, spans):
  dev = sessions[0].k[0].device
  pos = torch.tensor(
    [
      p for sess, (s, e) in zip(sessions, spans)
      for p in range(sess.t, sess.t + e - s)
    ],
    dtype=torch.long, device=dev,
  )
  new_kvs = model.encode_context(hidden, pos)
  for sess, (s, e) in zip(sessions, spans):
    start, end = sess.t, sess.t + e - s
    for layer, (k_all, v_all) in enumerate(new_kvs):
      sess.k[layer][start : end] = k_all[s : e]
      sess.v[layer][start : end] = v_all[s : e]
    sess.t = end

def pad_sessions(d_sessions, seqs):
  lens   = [s.t for s in d_sessions]
  layers = len(d_sessions[0].k)
  device = d_sessions[0].k[0].device
  if len(d_sessions) == 1:
    s = d_sessions[0]
    padded = tuple(
      (s.k[i][: s.t][None], s.v[i][: s.t][None]) for i in range(layers)
    )
  else:
    c_max = max(lens)

    def pad(layer, attr):
      return torch.stack([
        F.pad(getattr(s, attr)[layer][: s.t], (0, 0, 0, 0, 0, c_max - s.t))
        for s in d_sessions
      ])

    padded = tuple((pad(i, 'k'), pad(i, 'v')) for i in range(layers))

  ctx_lens    = torch.tensor(lens, dtype=torch.long, device=device)
  last_tokens = torch.tensor([seq.token_ids[-1] for seq in seqs], device=device)
  return padded, ctx_lens, last_tokens

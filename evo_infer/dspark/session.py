import torch

class Session:
  def __init__(self, model, len_prompt, max_new_tokens):
    self.model = model
    self.t     = 0

    cfg   = model.params.dspark
    w     = model.src_encoder.out_norm.weight
    size  = len_prompt + max_new_tokens
    shape = (size, cfg.num_kv_heads, cfg.head_dim)

    self.k = [w.new_empty(shape) for _ in range(cfg.num_layers)]
    self.v = [w.new_empty(shape) for _ in range(cfg.num_layers)]

  # hiddens: tuple[(n, d_model) * 4]
  @torch.no_grad()
  def commit(self, hiddens):
    n   = len(hiddens[0])
    beg = self.t
    end = beg + n
    pos = torch.arange(beg, end, device=self.k[0].device)
    new_kvs = self.model.encode(hiddens, pos)
    for i, (k_new, v_new) in enumerate(new_kvs):
      self.k[i][beg : end] = k_new
      self.v[i][beg : end] = v_new
    self.t = end

@torch.no_grad()
def commit_batch(model, sessions, hiddens, spans):
  dev = sessions[0].k[0].device
  pos = torch.tensor(
    [
      p for sess, (s, e) in zip(sessions, spans)
      for p in range(sess.t, sess.t + e - s)
    ],
    dtype=torch.long, device=dev,
  )
  new_kvs = model.encode(hiddens, pos)
  for sess, (s, e) in zip(sessions, spans):
    start, end = sess.t, sess.t + e - s
    for layer, (k_all, v_all) in enumerate(new_kvs):
      sess.k[layer][start : end] = k_all[s : e]
      sess.v[layer][start : end] = v_all[s : e]
    sess.t = end

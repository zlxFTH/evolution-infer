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

# hiddens: tuple[(total, d_model)] * 4, spans: list[(l, r)]
@torch.no_grad()
def commit(sessions, hiddens, spans):
  pos = []
  for session, (l, r) in zip(sessions, spans):
    pos.extend(range(session.t, session.t + r - l))

  pos     = torch.tensor(pos, dtype=torch.long, device=hiddens[0].device)
  new_kvs = sessions[0].model.encode(hiddens, pos)

  for session, (l, r) in zip(sessions, spans):
    beg = session.t
    end = beg + r - l
    for i, (k_new, v_new) in enumerate(new_kvs):
      session.k[i][beg : end] = k_new[l : r]
      session.v[i][beg : end] = v_new[l : r]
    session.t = end

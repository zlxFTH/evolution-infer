from glob import glob
import json
import os
from pathlib import Path
import random

from safetensors import safe_open
import torch
import torch.nn.functional as F
from torch import nn

from evo_infer.ops.rope import apply_interleaved_rope
from evo_infer.params import Params
from evo_infer.utils.norm import RMSNorm
from .utils.common import prefill_hidden
from .utils.features import row_turns

def _autocast(device, heads):
  dt = heads.lm_head.weight.dtype
  return torch.autocast(device.type, dtype=dt, enabled=dt != torch.float32)

HEAD_KEYS = {
  "model.embed_tokens.weight",
  "model.norm.weight",
  "lm_head.weight",
}

class FrozenHeads:
  def __init__(self, embed_tokens, norm, lm_head, params):
    self.embed_tokens = embed_tokens
    self.norm         = norm
    self.lm_head      = lm_head
    self.params       = params

  @classmethod
  def from_model(cls, target):
    return cls(
      target.model.embed_tokens,
      target.model.norm,
      target.lm_head,
      target.params,
    )

  @torch.no_grad()
  def target_logits(self, last_hidden):
    return self.lm_head(self.norm(last_hidden))

def load_frozen_heads(model_dir, device="cuda", dtype=torch.bfloat16):
  params = Params()
  m      = params.model
  embed  = nn.Embedding(m.vocab_size, m.hidden_size)
  norm   = RMSNorm(m.hidden_size)
  lm     = nn.Linear(m.hidden_size, m.vocab_size, bias=False)
  targets = {
    "model.embed_tokens.weight": embed.weight,
    "model.norm.weight":         norm.weight,
    "lm_head.weight":            lm.weight,
  }
  index_path = Path(model_dir) / "model.safetensors.index.json"
  if index_path.is_file():
    wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    want = set()
    for name, fname in wmap.items():
      if name.replace("model.language_model.", "model.", 1) in targets:
        want.add(os.path.join(model_dir, fname))
    files = sorted(want)
  else:
    files = sorted(glob(os.path.join(model_dir, "*.safetensors")))
  assert files, f"no safetensors found in {model_dir}"
  loaded = set()
  for file in files:
    with torch.no_grad(), safe_open(file, framework="pt", device="cpu") as f:
      for name in f.keys():
        if name.startswith(("model.visual.", "mtp.")):
          continue
        para_name = name.replace("model.language_model.", "model.", 1)
        if para_name not in targets:
          continue
        tensor = f.get_tensor(name)
        assert targets[para_name].shape == tensor.shape
        targets[para_name].copy_(tensor)
        loaded.add(para_name)
    if loaded == HEAD_KEYS:
      break
  assert loaded == HEAD_KEYS, f"missing head weights: {HEAD_KEYS - loaded}"
  for mod in (embed, norm, lm):
    mod.to(device=device, dtype=dtype).eval().requires_grad_(False)
  return FrozenHeads(embed, norm, lm, params)

def dspark_loss(draft_logits, conf_probs, target_logits, target_tokens, params):
  d     = params.dspark
  log_p = F.log_softmax(draft_logits.float(), dim=-1)
  q     = F.softmax(target_logits.detach().float(), dim=-1)
  kl    = -(q * log_p).sum(-1)
  tv    = 0.5 * (log_p.exp() - q).abs().sum(-1)
  conf  = F.binary_cross_entropy(
    conf_probs.float(), (1.0 - tv).clamp(0.0, 1.0).detach(), reduction="none",
  )
  w = (
    -torch.arange(draft_logits.size(1), device=draft_logits.device).float()
    / d.loss_decay_gamma
  ).exp()
  loss = kl + d.tv_weight * tv + d.conf_weight * conf
  return (loss * (w / w.sum())).sum(1).mean()

def prefix_distill_loss(prefix_logits, target_logits, target_tokens, params):
  d     = params.dspark
  log_p = F.log_softmax(prefix_logits.float(), dim=-1)
  q     = F.softmax(target_logits.detach().float(), dim=-1)
  kl    = -(q * log_p).sum(-1).mean()
  tv    = 0.5 * (log_p.exp() - q).abs().sum(-1).mean()
  return kl + d.tv_weight * tv

def sample_ctx_neg(p_in, pos_toks, all_tokens, vocab_size, rng):
  # Prefer historical bigram successors of p_in != pos_tok to match real copy
  # divergence and wrong-branch tokens seen by VerifyHead in Mix mode.
  bigrams = {}
  for a, b in zip(all_tokens, all_tokens[1:]):
    bigrams.setdefault(a, []).append(b)
  pool_len = len(all_tokens)
  out      = []
  for prev_tok, p_tok in zip(p_in.tolist(), pos_toks.tolist()):
    cands = [t for t in bigrams.get(prev_tok, ()) if t != p_tok]
    if cands:
      pick = cands[rng.randrange(len(cands))]
    else:
      pick = all_tokens[rng.randrange(pool_len)]
      if pick == p_tok:
        pick = (p_tok + 1) % vocab_size
    out.append(pick)
  return torch.tensor(out, dtype=torch.long, device=pos_toks.device)

def verify_head_loss(
  drafter, h_prefix, target_logits, p_in, all_tokens, heads, rng,
):
  h_det    = h_prefix.detach()
  top2     = target_logits.detach().topk(2, dim=-1).indices
  pos_toks = top2[:, 0]
  neg_rk2  = top2[:, 1]
  neg_ctx  = sample_ctx_neg(
    p_in, pos_toks, all_tokens, heads.params.model.vocab_size, rng,
  )

  pos_z = drafter.verify_logits(
    h_det, pos_toks, heads.embed_tokens, heads.lm_head,
  )
  rk2_z = drafter.verify_logits(
    h_det, neg_rk2, heads.embed_tokens, heads.lm_head,
  )
  ctx_z = drafter.verify_logits(
    h_det, neg_ctx, heads.embed_tokens, heads.lm_head,
  )
  bce_pos = F.binary_cross_entropy_with_logits(pos_z, torch.ones_like(pos_z))
  bce_rk2 = F.binary_cross_entropy_with_logits(rk2_z, torch.zeros_like(rk2_z))
  bce_ctx = F.binary_cross_entropy_with_logits(ctx_z, torch.zeros_like(ctx_z))
  return 0.5 * bce_pos + 0.25 * bce_rk2 + 0.25 * bce_ctx

def conversation_spans(row):
  # Return concatenated token ids and (gen_start, turn_end) for assistant turns.
  tokens, spans = [], []
  for turn in row_turns(row):
    tokens.extend(turn["prompt_ids"])
    gen_start = len(tokens)
    tokens.extend(turn["cot_ids"])
    tokens.extend(turn["output_ids"])
    turn_end = len(tokens)
    if turn_end > gen_start:
      spans.append((gen_start, turn_end))
  return tokens, spans

def training_example(row, normal_size):
  tokens, spans = conversation_spans(row)
  anchors = [
    pos for gen_start, turn_end in spans
    for pos in range(max(1, gen_start - 1), turn_end - normal_size)
  ]
  return (tokens, anchors, spans) if anchors else None

def sample_prefix_spans(spans, mix_size, num_prefixes, rng):
  cands = [
    (pos, min(mix_size, turn_end - 1 - pos))
    for gen_start, turn_end in spans
    for pos in range(max(1, gen_start - 1), turn_end - 1)
  ]
  if not cands:
    return [], []
  picked = rng.sample(cands, min(num_prefixes, len(cands)))
  starts = [s for s, _ in picked]
  lens   = [length for _, length in picked]
  return starts, lens

def markov_features(markov, h, prev_emb):
  return markov.gate(h).sigmoid() * markov.in_proj(prev_emb)

def _layer_dense(layer, x, pos, ctx_kv, attn_mask):
  m, d    = layer.params.model, layer.params.dspark
  b, s, _ = x.shape
  nh, nkv = d.num_heads, d.num_kv_heads
  hd      = d.head_dim

  h = layer.attn_norm(x)
  q = apply_interleaved_rope(
    layer.q_proj(h).view(b, s, nh, hd), pos[..., None], m.base,
  )
  k_blk = apply_interleaved_rope(
    layer.k_proj(h).view(b, s, nkv, hd), pos[..., None], m.base,
  )
  v_blk = layer.v_proj(h).view(b, s, nkv, hd)

  k_ctx, v_ctx = ctx_kv
  k   = torch.cat((k_ctx, k_blk), dim=1).transpose(1, 2)
  v   = torch.cat((v_ctx, v_blk), dim=1).transpose(1, 2)
  out = F.scaled_dot_product_attention(
    q.transpose(1, 2), k, v, attn_mask=attn_mask, enable_gqa=nh != nkv,
  )
  x = x + layer.attn_out(out.transpose(1, 2).reshape(b, s, nh * hd))
  return x + layer.ffn(x)

def _run_packed(drafter, ctx_kvs, x, pos, seq_starts, intra_mask):
  ctx_pos  = torch.arange(ctx_kvs[0][0].size(0), device=x.device)
  ctx_mask = ctx_pos[None, :] < seq_starts[:, None]
  mask     = torch.cat((ctx_mask, intra_mask), dim=1)[None, None]
  x, pos   = x[None], pos[None]
  for layer, (k_ctx, v_ctx) in zip(drafter.layers, ctx_kvs):
    x = _layer_dense(layer, x, pos, (k_ctx[None], v_ctx[None]), mask)
  return drafter.out_norm(x)[0]

def blocks_hidden(drafter, ctx_kvs, starts, start_tokens, embed_tokens):
  dev    = starts.device
  n, s   = len(starts), drafter.normal_size + 1
  x      = drafter.pack_blocks(embed_tokens(start_tokens)).reshape(n * s, -1)
  pos    = (starts[:, None] + torch.arange(s, device=dev)).reshape(n * s)
  blk_id = torch.arange(n, device=dev).repeat_interleave(s)
  intra  = blk_id[:, None] == blk_id[None, :]
  h      = _run_packed(drafter, ctx_kvs, x, pos, starts[blk_id], intra)
  return h.view(n, s, -1)[:, 1:]

def score_blocks(
  drafter, h, start_tokens, target_tokens, embed_tokens, lm_head,
):
  prev = torch.cat((start_tokens[:, None], target_tokens[:, :-1]), dim=1)
  m    = markov_features(drafter.markov, h, embed_tokens(prev))
  conf = drafter.conf_head.logits(h, m).sigmoid()
  return lm_head(h) + drafter.markov.w2(m), conf

def prefix_hidden(
  drafter, ctx_kvs, starts, prefix_tokens, span_lens, embed_tokens,
):
  dev      = prefix_tokens.device
  lens_t   = torch.tensor(span_lens, dtype=torch.long, device=dev)
  span_id  = torch.arange(len(span_lens), device=dev).repeat_interleave(lens_t)
  offs     = torch.cat([torch.arange(l, device=dev) for l in span_lens])
  starts_t = torch.tensor(starts, dtype=torch.long, device=dev)
  intra    = (span_id[:, None] == span_id[None, :]) & (
    offs[:, None] >= offs[None, :]
  )
  return _run_packed(
    drafter, ctx_kvs, embed_tokens(prefix_tokens), starts_t[span_id] + offs,
    starts_t[span_id], intra,
  )

def forward_train(
  drafter, prefix_hiddens, starts, start_tokens, target_tokens,
  embed_tokens, lm_head,
):
  ctx_pos = torch.arange(len(prefix_hiddens[0]), device=starts.device)
  ctx_kvs = drafter.encode(prefix_hiddens, ctx_pos)
  h       = blocks_hidden(drafter, ctx_kvs, starts, start_tokens, embed_tokens)
  return score_blocks(
    drafter, h, start_tokens, target_tokens, embed_tokens, lm_head,
  )

def dual_loss_from_hidden(
  drafter, heads, selected, tokens, anchors_pool, spans, rng,
  num_anchors, num_prefixes,
):
  params = drafter.params
  d      = params.dspark
  dev    = next(drafter.parameters()).device
  k      = d.normal_size

  picked_a = rng.sample(anchors_pool, min(num_anchors, len(anchors_pool)))
  p_starts, p_lens = sample_prefix_spans(
    spans, d.mix_size, num_prefixes, rng,
  )
  max_a = max(picked_a) + k
  max_p = max(
    (s + length for s, length in zip(p_starts, p_lens)), default=0,
  )
  need_len = max(max_a, max_p)
  sel_dev  = tuple(
    h[:need_len].to(dev, non_blocking=True) for h in selected
  )
  ids = torch.tensor(tokens[:need_len + 1], dtype=torch.long, device=dev)

  anchors = torch.tensor(picked_a, dtype=torch.long, device=dev)
  steps   = anchors[:, None] + torch.arange(k, device=dev)
  a_toks  = ids[anchors]
  t_toks  = ids[steps + 1]

  with torch.no_grad(), _autocast(dev, heads):
    t_logits_a = heads.target_logits(sel_dev[-1][steps])

  if p_starts:
    p_pos = torch.cat([
      torch.arange(s, s + length, dtype=torch.long, device=dev)
      for s, length in zip(p_starts, p_lens)
    ])
    p_in  = ids[p_pos]
    p_tgt = ids[p_pos + 1]
    with torch.no_grad(), _autocast(dev, heads):
      t_logits_p = heads.target_logits(sel_dev[-1][p_pos])
  else:
    p_in = p_tgt = t_logits_p = None

  ctx_pos = torch.arange(need_len, device=dev)
  with _autocast(dev, heads):
    ctx_kvs = drafter.encode(sel_dev, ctx_pos)
    h_blk = blocks_hidden(
      drafter, ctx_kvs, anchors, a_toks, heads.embed_tokens,
    )
    d_logits, conf = score_blocks(
      drafter, h_blk, a_toks, t_toks, heads.embed_tokens, heads.lm_head,
    )
    if p_starts:
      h_pref = prefix_hidden(
        drafter, ctx_kvs, p_starts, p_in, p_lens, heads.embed_tokens,
      )
      p_logits = heads.lm_head(h_pref)
    else:
      h_pref = p_logits = None

  loss_block = dspark_loss(d_logits, conf, t_logits_a, t_toks, params)
  if p_starts:
    loss_prefix = prefix_distill_loss(p_logits, t_logits_p, p_tgt, params)
    with _autocast(dev, heads):
      loss_verify = verify_head_loss(
        drafter, h_pref, t_logits_p, p_in, tokens[:need_len + 1], heads, rng,
      )
  else:
    loss_prefix = loss_block.new_zeros(())
    loss_verify = loss_block.new_zeros(())

  total = (
    loss_block
    + d.prefix_weight * loss_prefix
    + d.verify_weight * loss_verify
  )
  return {
    "total":  total,
    "block":  loss_block,
    "prefix": loss_prefix,
    "verify": loss_verify,
  }

def train_loss(target, drafter, example, rng, num_anchors, num_prefixes=2):
  dev = next(drafter.parameters()).device
  tokens, anchors_pool, spans = example
  ids = torch.tensor(tokens[:-1], dtype=torch.long, device=dev)
  with torch.no_grad():
    _, selected = prefill_hidden(target, ids)
  heads = FrozenHeads.from_model(target)
  losses = dual_loss_from_hidden(
    drafter, heads, selected, tokens, anchors_pool, spans, rng,
    num_anchors, num_prefixes,
  )
  return losses["total"]

def fit_sts_temperatures(conf_logits, accept_labels, steps=200, lr=0.05):
  logits, labels = conf_logits.float(), accept_labels.float()
  dev = logits.device
  temps = torch.ones(logits.size(1), device=dev)
  prefix_surv = labels.cumprod(1)
  prev = torch.ones_like(prefix_surv[:, 0])
  for k in range(logits.size(1)):
    log_t = torch.zeros((), device=dev, requires_grad=True)
    opt = torch.optim.Adam([log_t], lr=lr)
    for _ in range(steps):
      opt.zero_grad()
      surv = (prev * (logits[:, k] / log_t.exp()).sigmoid()).clamp(
        1e-6, 1.0 - 1e-6,
      )
      F.binary_cross_entropy(surv, prefix_surv[:, k]).backward()
      opt.step()
    temps[k] = log_t.exp().detach()
    prev = prev * (logits[:, k] / temps[k]).sigmoid()
  return temps

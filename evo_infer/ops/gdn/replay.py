from pathlib import Path

from ..cuda_ext import load_cuda

def build_replay(model, cache, params):
  src = Path(__file__).resolve().parents[3] / "csrc" / "batched_replay.cu"
  ext = load_cuda("evo_infer_batched_replay", src)
  weights = [
    (a.layer_id, a._conv_w, a.A_log, a.dt_bias)
    for layer in model.model.layers if not layer.is_full
    for a in (layer.linear_attn,)
  ]
  return ext.Replay(
    cache.conv_buf, cache.recur_buf, weights,
    params.runtime.max_tot_tokens - 1,
  )

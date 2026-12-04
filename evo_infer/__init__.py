from importlib import import_module

_EXPORTS = {
  "BatchContext": ".cache.batch_cache",
  "Cache": ".cache.cache",
  "DecodeStats": ".decode.spec_decode",
  "LLM": ".llm",
  "LLMEngine": ".engine.engine",
  "PagedCache": ".cache.batch_cache",
  "Params": ".params",
  "QwenForCausalLM": ".model.qwen",
  "RMSNorm": ".model.norm",
  "Sequence": ".engine.sequence",
  "generate_with_copy": ".decode.spec_decode",
  "load_model": ".model.load",
}
__all__ = list(_EXPORTS)

def __getattr__(name):
  # Let callers patch evo_infer.model.constant before modules read it.
  if name not in _EXPORTS:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  return getattr(import_module(_EXPORTS[name], __name__), name)

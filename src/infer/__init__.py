from importlib import import_module

_EXPORTS = {
  "BatchContext": ".batch_cache",
  "Cache": ".cache",
  "DecodeStats": ".spec_decode",
  "EngineConfig": ".engine",
  "LLM": ".qwen",
  "LLMEngine": ".engine",
  "PagedCache": ".batch_cache",
  "RMSNorm": ".norm",
  "SamplingParams": ".sampling",
  "Sequence": ".sequence",
  "generate_with_copy": ".spec_decode",
  "load_model": ".load",
}
__all__ = list(_EXPORTS)

def __getattr__(name):
  # Let callers patch infer.constant before modules read its values.
  if name not in _EXPORTS:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  return getattr(import_module(_EXPORTS[name], __name__), name)

from .engine.engine import LLMEngine
from .model.qwen import QwenForCausalLM
from .params import Params

def _load_tokenizer(path: str):
  from transformers import AutoTokenizer
  return AutoTokenizer.from_pretrained(path, local_files_only=True)

class LLM:
  def __init__(self, model_path, params=None, copy=None, dspark=None):
    params = params or Params()
    path = str(model_path)
    self.tokenizer = _load_tokenizer(path)
    model = QwenForCausalLM.from_pretrained(
      path, params.runtime.device, cfg=params.model,
    )
    self.engine = LLMEngine(
      model, params=params, copy=copy, dspark=dspark,
    )

  def generate(self, prompts: list[str]) -> list[str]:
    ids = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    outputs = self.engine.generate(ids)
    return [
      self.tokenizer.decode(out, skip_special_tokens=True) for out in outputs
    ]

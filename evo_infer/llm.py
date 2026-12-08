from .engine.engine import LLMEngine
from .model.qwen import Qwen

def _load_tokenizer(path):
  from transformers import AutoTokenizer
  return AutoTokenizer.from_pretrained(path, local_files_only=True)

class LLM:
  def __init__(self, model_path, params):
    path = str(model_path)
    self.tokenizer = _load_tokenizer(path)
    model = Qwen.from_pretrained(path, params)
    self.engine = LLMEngine(model, params)

  def generate(self, prompts):
    ids = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    outputs = self.engine.generate(
      ids, self.engine.params.runtime.max_gen_tokens,
    )
    return [
      self.tokenizer.decode(out, skip_special_tokens=True) for out in outputs
    ]

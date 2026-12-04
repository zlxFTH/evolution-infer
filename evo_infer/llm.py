from . import LLMEngine, QwenForCausalLM, load_model
from . import params
from .dspark import DSparkEngine
from .engine.copy_engine import CopyEngine

def _load_tokenizer(path: str):
  from transformers import AutoTokenizer
  return AutoTokenizer.from_pretrained(path, local_files_only=True)

class LLM:
  def __init__(self, model_path, draft="ar", drafter=None):
    path = str(model_path)
    self.tokenizer = _load_tokenizer(path)
    model = QwenForCausalLM()
    load_model(model, path)
    model = model.to(params.runtime.device).eval()
    if draft == "ar":
      self.engine = LLMEngine(model)
    elif draft == "dspark":
      self.engine = DSparkEngine(model, drafter)
    else:
      self.engine = CopyEngine(model, draft, drafter)

  def generate(self, prompts: list[str]) -> list[str]:
    ids = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    outputs = self.engine.generate(ids)
    return [
      self.tokenizer.decode(out, skip_special_tokens=True) for out in outputs
    ]

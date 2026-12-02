from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import rmtree
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "download/copygen"
BASE_URL = "https://raw.githubusercontent.com/mbzuai-nlp/CopyGen/main/data"
DOMAINS = ("code", "contract", "literature", "random_sequence")
MANIFEST_SHA256 = (
  "b4b31a85be20d0316932deb1d72a407b82084d6f388589b95b9dc83c1ea12de6"
)

def digest_row(rel):
  path = RAW_DIR / rel
  with path.open("rb") as stream:
    digest = file_digest(stream, "sha256").hexdigest()
  return f"{rel}\t{path.stat().st_size}\t{digest}\n"

def main():
  rmtree(RAW_DIR, ignore_errors=True)
  RAW_DIR.mkdir(parents=True, exist_ok=True)

  jobs = sorted(
    (f"{dom}/{split}.jsonl", f"copygen_{split}_{dom}.jsonl")
    for dom in DOMAINS
      for split in ("train", "test")
  )

  def download(job):
    src, dst = job
    for attempt in range(3):
      try:
        urlretrieve(f"{BASE_URL}/{src}", RAW_DIR / dst)
        return dst
      except Exception:
        if attempt == 2:
          raise

  with ThreadPoolExecutor(4) as pool:
    files = list(pool.map(download, jobs))
    lines = list(pool.map(digest_row, sorted(files)))
  
  manifest = sha256("".join(lines).encode("utf-8")).hexdigest()
  assert manifest == MANIFEST_SHA256, "CopyGen 数据集下载检验失败。"
  
  print("CopyGen 数据集下载成功。", flush=True)

if __name__ == "__main__":
  main()

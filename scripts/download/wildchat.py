from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import rmtree

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "download/wildchat"
REPO_ID = "allenai/WildChat-1M"
REVISION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"
SHARDS = 14
MANIFEST_SHA256 = (
  "20d2f387d6ecbb1ad522c921cdc0863e3c919df2370f1e892cb76036e02d8161"
)

def digest_row(rel):
  path = RAW_DIR / rel
  with path.open("rb") as stream:
    digest = file_digest(stream, "sha256").hexdigest()
  return f"{rel}\t{path.stat().st_size}\t{digest}\n"

def main():
  def download(rel):
    return hf_hub_download(
      REPO_ID, rel, repo_type="dataset", revision=REVISION, local_dir=RAW_DIR,
    )

  rmtree(RAW_DIR, ignore_errors=True)
  files = [f"data/train-{i:05d}-of-{SHARDS:05d}.parquet" for i in range(SHARDS)]
  with ThreadPoolExecutor(8) as pool:
    list(pool.map(download, files))
    lines = list(pool.map(digest_row, sorted(files)))
  manifest = sha256("".join(lines).encode("utf-8")).hexdigest()
  assert manifest == MANIFEST_SHA256, "WildChat 数据集下载检验失败。"
  print("WildChat 数据集下载成功。", flush=True)

if __name__ == "__main__":
  main()

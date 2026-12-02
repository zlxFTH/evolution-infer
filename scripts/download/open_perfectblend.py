from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import rmtree

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "download/open_perfectblend"
REPO_ID = "mlabonne/open-perfectblend"
REVISION = "af60f3c18201652a83a93f46fcfee1b646ba3df7"
SHARDS = 6
MANIFEST_SHA256 = (
  "802c0e5735726536185f30cbb7766b08c415eff40541710e99fca3f7ae554d69"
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
  with ThreadPoolExecutor(3) as pool:
    list(pool.map(download, files))
    lines = list(pool.map(digest_row, sorted(files)))
  manifest = sha256("".join(lines).encode("utf-8")).hexdigest()
  assert manifest == MANIFEST_SHA256, (
    "Open-PerfectBlend 数据集下载检验失败。"
  )
  print("Open-PerfectBlend 数据集下载成功。", flush=True)

if __name__ == "__main__":
  main()

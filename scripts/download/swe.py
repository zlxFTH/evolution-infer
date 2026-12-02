from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import rmtree

from huggingface_hub import hf_hub_download
from pyarrow.parquet import read_table

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "download/swe_chat"
REPO_ID = "SALT-NLP/SWE-chat"
REVISION = "202b071f18e03c79df5a7287565ce2ebc5ee7756"
AGENTS = ("Claude Code", "Codex")
MANIFEST_SHA256 = (
  "14da759b0fc9ae00f9ce0c059a458aa7b961b9877a19ce26ee5c651467c02a53"
)

def digest_row(rel):
  path = RAW_DIR / rel
  with path.open("rb") as stream:
    digest = file_digest(stream, "sha256").hexdigest()
  return f"{rel}\t{path.stat().st_size}\t{digest}\n"

def main():
  rmtree(RAW_DIR, ignore_errors=True)

  def download(rel, dest=RAW_DIR):
    return hf_hub_download(
      REPO_ID, rel, repo_type="dataset", revision=REVISION, local_dir=dest,
    )
  meta = download("sessions.parquet", RAW_DIR / "meta")

  rows = read_table(meta, columns=["agent", "transcript_path"]).to_pylist()

  files = sorted({
    r["transcript_path"]
    for r in rows
      if r["agent"] in AGENTS and r["transcript_path"]
  })

  with ThreadPoolExecutor(16) as pool:
    list(pool.map(download, files))
    lines = list(pool.map(digest_row, ["meta/sessions.parquet", *files]))

  manifest = sha256("".join(lines).encode("utf-8")).hexdigest()
  assert manifest == MANIFEST_SHA256, "SWE 数据集下载检验失败。"

  print("SWE 数据集下载成功。", flush=True)

if __name__ == "__main__":
  main()

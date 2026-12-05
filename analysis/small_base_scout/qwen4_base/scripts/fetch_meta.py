"""Qwen4 base measurement (coordinator 12-05): fetch the FP8 repo's small files (config, tokenizer, templates),
no weights. HF_HOME=/storage/wxu/huggingface (token read from its file)."""
import sys
from huggingface_hub import snapshot_download, HfApi
repo = "Qwen/Qwen4-35B-A3B-FP8"
info = HfApi().model_info(repo, files_metadata=True)
print("sha", info.sha)
tot = 0
for s in info.siblings:
    tot += s.size or 0
    if not s.rfilename.endswith(".safetensors"):
        print(f"{s.size or 0:>14,}  {s.rfilename}")
print(f"total {tot:,} bytes in {len(info.siblings)} files")
p = snapshot_download(repo, revision=info.sha, ignore_patterns=["*.safetensors"])
print("snapshot", p)

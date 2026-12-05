"""Qwen4 base measurement (coordinator 12-05, owner-approved download): the whole FP8 repo at a pinned revision.
HF_HOME=/storage/wxu/huggingface (token read from its file). Resumable."""
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen4-35B-A3B-FP8", revision="4d35041fcd017a5608bd83bb65388757919d029c", max_workers=8)
print("snapshot", p, flush=True)

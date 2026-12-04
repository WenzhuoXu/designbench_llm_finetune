"""Infra check before the 9B SFT (owner 12-04): the causal-conv1d kernel is importable, transformers detects it (so the
Qwen3.5 GatedDeltaNet layers use it instead of the PyTorch reference fallback), and its output matches PyTorch's
reference causal conv on GatedDeltaNet shapes (bf16, 8192 channels, kernel 4, SiLU) at 4k and 65k tokens.
Exit 0 only when all hold."""
import sys

import torch
import torch.nn.functional as F
from transformers.utils.import_utils import is_causal_conv1d_available

import causal_conv1d
from causal_conv1d import causal_conv1d_fn

ok = True
print("causal_conv1d %s at %s" % (causal_conv1d.__version__, causal_conv1d.__file__))
avail = is_causal_conv1d_available()
print("transformers is_causal_conv1d_available: %s" % avail)
ok &= bool(avail)
torch.manual_seed(0)
for T in (4096, 65536):
    D, K = 8192, 4
    x = torch.randn(1, D, T, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, K, device="cuda", dtype=torch.bfloat16) * 0.5
    b = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.1
    y = causal_conv1d_fn(x, w, b, activation="silu").float()
    ref = F.silu(F.conv1d(x.float(), w.float().unsqueeze(1), b.float(), padding=K - 1, groups=D)[..., :T])
    d = (y - ref).abs()
    good = d.max().item() <= 0.1 and d.mean().item() <= 5e-3
    print("T %d: max abs diff %.4f, mean abs diff %.6f (output mean abs %.3f) -> %s"
          % (T, d.max().item(), d.mean().item(), ref.abs().mean().item(), "ok" if good else "MISMATCH"))
    ok &= good
print("CHECK_CC", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

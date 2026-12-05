"""CPU-only checks inside the vllm qwen4 image (no CUDA context is created)."""
import glob, json, os, re, sys
import torch, transformers, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__)
print("torch arch flags:", torch._C._cuda_getArchFlags())
try:
    import flashinfer
    print("flashinfer", flashinfer.__version__, os.path.dirname(flashinfer.__file__))
    d = os.path.dirname(flashinfer.__file__)
    cake = [p for p in glob.glob(d + "/**/*", recursive=True) if "cake" in os.path.basename(p).lower()]
    print("flashinfer files named *cake*:", len(cake), [os.path.relpath(p, d) for p in cake[:8]])
except Exception as e:
    print("flashinfer import:", type(e).__name__, e)
from vllm.model_executor.models.registry import ModelRegistry
arch = json.load(open(sys.argv[1] + "/config.json")).get("architectures")
print("config architectures", arch, "| registered:", [a for a in ModelRegistry.get_supported_archs() if a in (arch or [])])
vd = os.path.dirname(vllm.__file__)
pat = re.compile(r"QSA NVFP4 is not supported|is_device_capability|has_device_capability|DeviceCapability\(|cake|CAKE")
hits = []
for p in glob.glob(vd + "/**/*.py", recursive=True):
    if "qsa" not in p.lower() and "qwen4" not in p.lower() and "sparse" not in p.lower():
        continue
    for i, l in enumerate(open(p, errors="replace")):
        if pat.search(l):
            hits.append("%s:%d: %s" % (os.path.relpath(p, vd), i + 1, l.strip()[:150]))
print("capability / CAKE lines in qsa/qwen4/sparse files (%d):" % len(hits))
print("\n".join(hits[:60]))
so = glob.glob(vd + "/_C*.so") + glob.glob(vd + "/*.abi3.so")
for s in so[:4]:
    b = open(s, "rb").read()
    print(os.path.basename(s), "sm_120 in binary:", b"sm_120" in b, "| sm_90a:", b"sm_90a" in b, "| sm_100:", b"sm_100" in b)

"""print the field layout of one rollout-cache file (reads)."""
import sys
import torch
b = torch.load(sys.argv[1], weights_only=False, map_location="cpu")
print({k: (type(v).__name__, len(v) if hasattr(v, "__len__") else v) for k, v in b.items() if k != "sampler_state"})
r = b["rows"][0]
for f, v in r.items():
    print(f, type(v).__name__, (tuple(v.shape) if hasattr(v, "shape") else str(v)[:1500]))
for r in b["rows"][:400]:
    for f, v in r.items():
        if not hasattr(v, "shape") and "tree" in str(v)[:100000] and "first" in str(v):
            s = str(v); i = s.find("'tree'"); print("TREE in", f, s[i:i+400]); break
    else:
        continue
    break

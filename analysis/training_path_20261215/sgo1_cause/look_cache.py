import sys, torch, json
g = torch.load(sys.argv[1], weights_only=False)
print("gpg keys", list(g.keys()), "rows", len(g["rows"]))
r0 = g["rows"][0]
for k, v in r0.items():
    if isinstance(v, torch.Tensor):
        print(" ", k, tuple(v.shape), v.dtype)
    else:
        s = repr(v)
        print(" ", k, type(v).__name__, s[:400])
print("tag0", g["tags"][0])
t = torch.load(sys.argv[2], weights_only=False)
print("teacher entries", len(t))
k0 = next(iter(t))
o = t[k0]
print("teacher key", k0, {k: (type(v).__name__, len(v) if hasattr(v, "__len__") else v) for k, v in o.items()})

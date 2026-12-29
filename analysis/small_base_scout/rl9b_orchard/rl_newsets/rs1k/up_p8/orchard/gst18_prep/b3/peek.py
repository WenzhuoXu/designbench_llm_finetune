import json, os, sys, itertools
R9 = "/project/community/wxu2/dopt_b1_9b"
def sh(o, d=0):
    if isinstance(o, dict):
        if d > 2: return "{%d}" % len(o)
        return {k: sh(v, d + 1) for k, v in o.items() if k not in ("witnesses_private",)}
    if isinstance(o, list): return "[%d]" % len(o)
    return str(o)[:60]
for r in ("fcr1/rollouts_gpg/step00001", "rs1k/rollouts_gpg/step00001", "tlc17b/rollouts_tlc/step00005"):
    for e in os.scandir(os.path.join(R9, r)):
        if not e.name.endswith(".jsonl"): continue
        L = open(e.path).read().split("\n")
        if '"T1pub_' not in L[0][:200000]: continue
        print("=====", e.path, len(L), os.path.getsize(e.path))
        for l in L[:2] + L[-4:]:
            if l.strip():
                print(json.dumps(sh(json.loads(l)))[:1500])
        break

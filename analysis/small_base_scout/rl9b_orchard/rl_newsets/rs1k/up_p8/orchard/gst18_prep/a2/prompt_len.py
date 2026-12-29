"""prompt_len.py GLOB...: prompt tokens the server counted, per T1pub decision. Reads stored episodes (finished and running); prints sizes only."""
import collections
import glob
import json
import sys

for g in sys.argv[1:]:
    by, top, dec, eps, out = collections.defaultdict(list), [], [], 0, []
    for p in glob.glob(g, recursive=True):
        eps += 1
        for l in open(p):
            if not l.endswith("\n"):
                continue
            v = json.loads(l)
            if v.get("t") is None or not isinstance(v.get("reply"), dict):
                continue
            u = v["reply"]
            n = u.get("prompt_tokens") or u.get("n_prompt") or (v.get("context") or {}).get("n_tokens")
            if n is None:
                print("keys", list(v["reply"]), list(v.get("context") or {}))
                sys.exit(1)
            by[v["t"]].append(n)
            dec.append(v["t"])
            top.append((n, v["t"], p.split("/")[-1]))
    top.sort(reverse=True)
    print(g, "| files", eps, "decisions", len(dec))
    if top:
        print("  largest", top[:3], "| at t = 39:", max(by.get(39, [0])), "of", len(by.get(39, [])), "| per t max", {t: max(by[t]) for t in (0, 1, 2, 3, 5, 10, 20, 30, 38) if t in by})

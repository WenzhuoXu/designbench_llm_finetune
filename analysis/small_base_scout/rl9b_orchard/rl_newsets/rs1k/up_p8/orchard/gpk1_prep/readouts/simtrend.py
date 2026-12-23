"""simtrend.py STEP_DIR CKPT: solve_wall_s of the live T1pub / T4 calls by 5-minute window of their end time, against
the number of op1p searches (t1p_spawn requests by mtime) started up to that window."""
import glob, json, os, sys, time
from collections import defaultdict
D, CK = sys.argv[1], sys.argv[2]
RUN = os.path.dirname(os.path.dirname(D.rstrip("/")))
W = defaultdict(lambda: defaultdict(list))
T0 = None
rows = []
for f in glob.glob(D + "/*.jsonl"):
    L = [json.loads(l) for l in open(f)]
    ft = L[-1]
    t_open = os.path.getmtime(f) - float(ft.get("wall_s") or 0)
    fam = L[0].get("family")
    for o in L:
        if o.get("type") == "decision" and (o.get("actor") or {}).get("checkpoint") == CK:
            oc = o.get("outcome") or {}
            if oc.get("kind") in ("solve", "divergence"):
                rows.append((t_open + float(o.get("wall_s") or 0), fam, float(oc.get("solve_wall_s") or 0)))
T0 = min(r[0] for r in rows)
sp = sorted(os.path.getmtime(p) for p in glob.glob(RUN + "/t1p_spawn/*"))
for t, fam, s in rows:
    W[int((t - T0) // 300)][fam].append(s)
for k in sorted(W):
    a = T0 + 300 * k
    n_sp = sum(1 for x in sp if a - 600 <= x < a + 300)
    print(time.strftime("%H:%M", time.localtime(a)),
          "  ".join(f"{fam} n {len(v):3d} mean {sum(v) / len(v):5.1f} s" for fam, v in sorted(W[k].items())),
          f"  op1p requests in the last 15 min {n_sp}")

"""cbd1 Stream 1 root split between drc (job j3786) and Orchard (stage 98v_cbd1s1_27b), coordinator 12-21.
usage: python split_roots.py ROOTS_JSON N_DRC STARTED_ON_DRC(comma list) OUTDIR
drc's beam_collect.main walks roots.json in a fixed round-robin order (T4, T3, T1pub) with 8 threads, so it starts the
roots in that order. drc keeps the first N_DRC of its order (every root it has already started must be among them);
Orchard takes the rest, split alternately into two halves (one per vLLM server). Writes roots_drc.txt,
roots_orchard.txt, roots_orch_a.txt, roots_orch_b.txt and drc_markers.json (the DONE.json each Orchard root gets in drc's
output so that drc skips it)."""
import json
import os
import sys
import time

roots = json.load(open(sys.argv[1]))["roots"]
n_drc = int(sys.argv[2])
started = set(x for x in sys.argv[3].split(",") if x)
out = sys.argv[4]
by = {}
for r in roots:
    by.setdefault(r["family"], []).append(r)
order = []                                              # = beam_collect.main's order
while any(by.values()):
    for f in ("T4", "T3", "T1pub"):
        if by.get(f):
            order.append(by[f].pop(0))
ids = [r["root_id"] for r in order]
assert len(ids) == len(set(ids)) == len(roots)
pos = {x: i for i, x in enumerate(ids)}
assert started <= set(ids), started - set(ids)
assert max(pos[x] for x in started) < n_drc, "a root drc started is past N_DRC"
drc, orch = order[:n_drc], order[n_drc:]
a, b = orch[0::2], orch[1::2]
os.makedirs(out, exist_ok=True)
for name, rr in (("roots_drc", drc), ("roots_orchard", orch), ("roots_orch_a", a), ("roots_orch_b", b)):
    with open(os.path.join(out, name + ".txt"), "w") as f:
        f.write("".join(r["root_id"] + "\n" for r in rr))
t = time.time()
mk = {r["root_id"]: {"root": r, "stop": "assigned_orchard", "stages": 0, "trajectory": None, "oracle": None,
                     "wall_s_this_run": 0.0, "time": t,
                     "note": "cbd1 Stream 1 root run on Orchard (stage 98v_cbd1s1_27b, dopt_b1_9b/cbd1_s1/s1/roots); "
                             "this marker only makes drc's collector skip it"} for r in orch}
json.dump(mk, open(os.path.join(out, "drc_markers.json"), "w"), indent=1)
fam = lambda rr: {f: sum(1 for r in rr if r["family"] == f) for f in ("T4", "T3", "T1pub")}
print(json.dumps({"drc": len(drc), "drc_fam": fam(drc), "orchard": len(orch), "orch_fam": fam(orch),
                  "orch_a": len(a), "orch_b": len(b), "started_on_drc": len(started)}))

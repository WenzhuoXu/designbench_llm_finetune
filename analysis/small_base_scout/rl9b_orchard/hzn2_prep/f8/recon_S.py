"""S per update of a run, from its seed and the logged per-update ranges (dopt/adv_range/*), as AdvScale.update folds
them: S_cell <- (1 - beta) S_cell + beta range_cell (a cell's first range sets it). Checked against the run's final
adv_scale.json. Writes the S the update STEP divided by.  recon_S.py SEED.json LOG FINAL.json STEP OUT.json"""
import json
import re
import sys

seed, log, final, step, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
st = json.load(open(seed))
S, b = dict(st["S"]), float(st.get("beta", 0.2))
PAT = re.compile(r"dopt/adv_range/([^:\s]+):(-?[0-9.eE+-]+)")
rng = {}
for line in open(log, errors="replace"):
    m = re.search(r"training/global_step:(\d+)", line)
    if not m:
        continue
    rng[int(m.group(1))] = {k: float(v) for k, v in PAT.findall(line)}
used = None
for s in sorted(rng):
    if s == step:
        used = dict(S)
    for k, v in rng[s].items():
        S[k] = v if k not in S else (1 - b) * S[k] + b * v
fin = json.load(open(final))["S"]
print("steps with ranges:", len(rng), "max diff reconstructed vs final:", max(abs(S[k] - fin[k]) for k in fin))
json.dump({"S": used, "gain": st.get("gain", 1.0), "beta": b, "note": "S before update %d, reconstructed" % step}, open(out, "w"), indent=1)
print("S used by update", step, json.dumps({k: round(v, 5) for k, v in sorted(used.items())}))

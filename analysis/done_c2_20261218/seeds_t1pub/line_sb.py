"""Per-line T1pub held-out summary on the scale of record (coordinator 12-27, added seeds).
Cells from cells.load (strict: every (problem, seed) cell needs a footer without `failed`; no cell filled in; nothing is
written while one is missing). Per line and seed set: S_40 = mean over problems of the seed mean, se over problems,
se over seeds (sd of the per-seed means / sqrt(n_seeds)), feasible at B (all and per circuit), q_B, wall time per episode.
Run with the harness on PYTHONPATH. usage: line_sb.py PROBLEMS OUT.json SEEDS(e.g. 0-20 or 3-20) LABEL=EPDIR ..."""
import json, math, re, statistics as st, sys
import cells as C

pf, out, srange = sys.argv[1], sys.argv[2], sys.argv[3]
lo, hi = (int(x) for x in srange.split("-"))
SEEDS = list(range(lo, hi + 1))
prob = C.problems(pf)
P = sorted(prob)
se = lambda xs: st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None
loaded = {lab: C.load(d, prob, SEEDS) for lab, d in (a.split("=", 1) for a in sys.argv[4:])}
infos = {lab: i for lab, (_, i) in loaded.items()}
C.require(infos)
res = {"problems": pf, "problems_sha256": C.sha256(pf), "seeds": SEEDS, "lines": {}}
for lab, (E, info) in loaded.items():
    pm = [st.mean(E[(p, k)]["S_B"] for k in SEEDS) for p in P]
    sm = [st.mean(E[(p, k)]["S_B"] for p in P) for k in SEEDS]
    walls = [e["wall_s"] for e in E.values() if e["wall_s"]]
    res["lines"][lab] = {"dir": info["src"], "files": info["files"], "footers": info["footers"],
                         "failed": len(info["failed"]), "cells": info["cells"], "n": len(P) * len(SEEDS),
                         "S40": st.mean(pm), "se_problems": se(pm), "se_seeds": se(sm),
                         "q_B": st.mean(st.mean(E[(p, k)]["q_B"] for k in SEEDS) for p in P),
                         "feasible": sum(e["feasible"] for e in E.values()),
                         "per_problem": {p: round(v, 4) for p, v in zip(P, pm)},
                         "feasible_per_problem": {p: sum(E[(p, k)]["feasible"] for k in SEEDS) for p in P},
                         "per_seed": {k: round(v, 4) for k, v in zip(SEEDS, sm)},
                         "wall_s_mean": st.mean(walls) if walls else None, "wall_s_max": max(walls) if walls else None}
json.dump(res, open(out, "w"), indent=1)
f3 = lambda x: "-" if x is None else f"{x:.3f}"
print("\n".join(C.header(pf, infos)) + "\n")
print("| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |")
print("|---|---|---|---|---|---|---|")
for lab, r in res["lines"].items():
    print(f"| {lab} | {lo}-{hi} | {r['cells']}/{r['n']} | {f3(r['S40'])} ({f3(r['se_problems'])} / {f3(r['se_seeds'])}) | "
          f"{r['feasible']}/{r['n']} | {f3(r['q_B'])} | "
          f"{'-' if not r['wall_s_mean'] else '%.0f s (%.0f s)' % (r['wall_s_mean'], r['wall_s_max'])} |")
print()
print(("Per circuit" if P[0].startswith("T1pub") else "Per problem") + ": S_40 (mean over seeds) and feasible at B (episodes / seeds)")
print()
print("| line | " + " | ".join(re.sub(r"^T[0-9a-z]+_", "", p) for p in P) + " |")
print("|---" * (len(P) + 1) + "|")
for lab, r in res["lines"].items():
    print(f"| {lab} | " + " | ".join(f"{r['per_problem'][p]:.3f}, {r['feasible_per_problem'][p]}/{len(SEEDS)}" for p in P) + " |")

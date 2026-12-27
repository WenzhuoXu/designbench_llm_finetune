"""Per-line T1pub held-out summary on the scale of record (coordinator 12-27, added seeds).
Each episode rescored against the record problem file (as dopt.rescore score). Per line and seed set: S_40 = mean over
problems of the seed mean, se over problems, se over seeds (sd of the per-seed means / sqrt(n_seeds)), feasible at B
(episodes / all), q_B, wall time per episode. Run with the harness on PYTHONPATH.
usage: line_sb.py PROBLEMS OUT.json SEEDS(e.g. 0-14 or 3-14) LABEL=EPDIR ..."""
import copy, glob, json, math, os, statistics as st, sys
from dopt.replay import read_log
from dopt.score import episode_score

pf, out, srange = sys.argv[1], sys.argv[2], sys.argv[3]
lo, hi = (int(x) for x in srange.split("-"))
SEEDS = list(range(lo, hi + 1))
prob = {json.loads(l)["problem_id"]: json.loads(l) for l in open(pf) if l.strip()}
se = lambda xs: st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None
res = {"problems": pf, "seeds": SEEDS, "lines": {}}
for arg in sys.argv[4:]:
    lab, d = arg.split("=", 1)
    E = {}
    for path in sorted(glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True)):
        for recs in read_log(path):
            h, foot = recs[0], recs[-1]
            if foot.get("type") != "footer" or int(h["seed"]) not in SEEDS:
                continue
            p = copy.deepcopy(h["problem"]); pid = h["problem_id"]
            p["witnesses_private"] = prob[pid]["witnesses_private"]
            p["objective"] = dict(prob[pid]["objective"]); p["objective"].setdefault("q_scale", "linear")
            sc = None if foot.get("failed") else episode_score([dict(h, problem=p)] + recs[1:])
            E[(pid, int(h["seed"]))] = {"S_B": sc["S_B"] if sc else 0.0, "q_B": sc["q_B"] if sc else 0.0,
                                         "feasible": bool(sc and sc.get("feasible_B")), "wall_s": foot.get("wall_s"),
                                         "failed": bool(foot.get("failed"))}
    P = sorted(prob)
    missing = [f"{p}__s{k}" for p in P for k in SEEDS if (p, k) not in E]
    g = lambda p, k, key: E[(p, k)][key] if (p, k) in E else 0.0
    pm = [st.mean(g(p, k, "S_B") for k in SEEDS) for p in P]
    sm = [st.mean(g(p, k, "S_B") for p in P) for k in SEEDS]
    walls = [e["wall_s"] for e in E.values() if e["wall_s"]]
    res["lines"][lab] = {"dir": d, "episodes": len(E), "missing": missing,
                         "S40": st.mean(pm), "se_problems": se(pm), "se_seeds": se(sm),
                         "q_B": st.mean(st.mean(g(p, k, "q_B") for k in SEEDS) for p in P),
                         "feasible": sum(e["feasible"] for e in E.values()), "n": len(P) * len(SEEDS),
                         "failed": sum(e["failed"] for e in E.values()),
                         "per_problem": {p: round(v, 4) for p, v in zip(P, pm)},
                         "per_seed": {k: round(v, 4) for k, v in zip(SEEDS, sm)},
                         "wall_s_mean": st.mean(walls) if walls else None, "wall_s_max": max(walls) if walls else None}
json.dump(res, open(out, "w"), indent=1)
f3 = lambda x: "-" if x is None else f"{x:.3f}"
print(f"| line | seeds | episodes | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |")
print("|---|---|---|---|---|---|---|")
for lab, r in res["lines"].items():
    print(f"| {lab} | {lo}-{hi} | {r['episodes']}/{r['n']} | {f3(r['S40'])} ({f3(r['se_problems'])} / {f3(r['se_seeds'])}) | "
          f"{r['feasible']}/{r['n']} | {f3(r['q_B'])} | "
          f"{'-' if not r['wall_s_mean'] else '%.0f s (%.0f s)' % (r['wall_s_mean'], r['wall_s_max'])} |")

"""Criterion 3 table: EngiBench Beams2D / HeatConduction2D, raw S_40 (= the footer's S_B at B 40, no finisher).

usage: eb_table.py OUT_PREFIX LINE=DIR [LINE=DIR ...] [--pair A:B ...]
  DIR holds one line's finished episode files (<condition>__s<seed>.jsonl). The first LINE is the reference of the pairs
  unless --pair names them; a pair A:B reports A minus B, paired on (condition, seed).
Per task and for the equal-weight mean of the two tasks:
  S_40 mean; SE over conditions (per-condition means over seeds, n = 10) and over seeds (per-seed means over conditions,
  n = 3); for the two-task mean the per-task SE over conditions combine as sqrt(a^2 + b^2) / 2 and the seed SE is taken
  over the per-seed two-task means. Feasible at call 40 (footer feasible_B), format-error rate (decisions whose outcome
  is malformed / all decisions), think-budget-reached rate (decisions with a forced close / all decisions).
Writes OUT_PREFIX.json (per-episode records + summaries) and OUT_PREFIX.md.
"""
import glob, json, math, os, re, sys

args = sys.argv[2:]
pairs = [a.split(":") for a in args[args.index("--pair") + 1:]] if "--pair" in args else None
lines = [a.split("=", 1) for a in (args[:args.index("--pair")] if "--pair" in args else args)]
TASKS = {"beams2d": "Beams2D", "heatconduction2d": "HeatConduction2D"}
mean = lambda x: sum(x) / len(x) if x else float("nan")


def se(x):
    if len(x) < 2:
        return float("nan")
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


def read(d):
    rows = {}
    for f in sorted(glob.glob(os.path.join(d, "engibench_*__s*.jsonl"))):
        L = [json.loads(l) for l in open(f)]
        h, foot = L[0], L[-1]
        if foot.get("type") != "footer" or foot.get("failed"):
            continue
        dec = [r for r in L if r.get("type") == "decision"]
        task = next(k for k in TASKS if ("engibench_" + k + "__") in h["problem_id"])
        sc = foot.get("score") or {}
        rows[(task, h["problem_id"], int(h["seed"]))] = {
            "episode": h["episode_id"], "task": TASKS[task], "condition": h["problem_id"], "seed": int(h["seed"]),
            "S40": sc.get("S_B"), "S20": sc.get("S_20"), "q40": sc.get("q_B"), "feasible40": bool(sc.get("feasible_B")),
            "objective40": sc.get("objective_B"), "decisions": len(dec),
            "malformed": sum(1 for r in dec if (r.get("outcome") or {}).get("kind") == "malformed"),
            "forced_close": sum(1 for r in dec if (r.get("reply") or {}).get("forced_close")),
            "calls_by_kind": (foot.get("ledger") or {}).get("by_kind"), "file": os.path.basename(f)}
    return rows


data = {name: read(d) for name, d in lines}
out = {"lines": {n: d for n, d in lines}, "summary": {}, "pairs": {}, "episodes": {n: list(r.values()) for n, r in data.items()}}


def cell(rows, task):
    R = [r for k, r in rows.items() if k[0] == task]
    conds = sorted({r["condition"] for r in R})
    seeds = sorted({r["seed"] for r in R})
    pc = [mean([r["S40"] for r in R if r["condition"] == c]) for c in conds]
    ps = [mean([r["S40"] for r in R if r["seed"] == s]) for s in seeds]
    dec = sum(r["decisions"] for r in R)
    return {"episodes": len(R), "conditions": len(conds), "seeds": seeds, "S40": mean([r["S40"] for r in R]),
            "se_conditions": se(pc), "se_seeds": se(ps), "per_seed": dict(zip(seeds, ps)),
            "feasible40": sum(r["feasible40"] for r in R),
            "format_error_rate": sum(r["malformed"] for r in R) / dec if dec else None,
            "think_budget_rate": sum(r["forced_close"] for r in R) / dec if dec else None, "decisions": dec}


for n, rows in data.items():
    s = {t: cell(rows, t) for t in TASKS}
    a, b = s["beams2d"], s["heatconduction2d"]
    seeds = sorted(set(a["per_seed"]) & set(b["per_seed"]))
    s["mean2"] = {"S40": (a["S40"] + b["S40"]) / 2, "se_conditions": math.sqrt(a["se_conditions"] ** 2 + b["se_conditions"] ** 2) / 2,
                  "se_seeds": se([(a["per_seed"][x] + b["per_seed"][x]) / 2 for x in seeds]),
                  "feasible40": a["feasible40"] + b["feasible40"], "episodes": a["episodes"] + b["episodes"],
                  "format_error_rate": (a["format_error_rate"] * a["decisions"] + b["format_error_rate"] * b["decisions"]) / (a["decisions"] + b["decisions"]),
                  "think_budget_rate": (a["think_budget_rate"] * a["decisions"] + b["think_budget_rate"] * b["decisions"]) / (a["decisions"] + b["decisions"])}
    out["summary"][n] = s

for A, B in (pairs or [(lines[i][0], lines[0][0]) for i in range(1, len(lines))]):
    res = {}
    for t in TASKS:
        keys = sorted(k for k in data[A] if k[0] == t and k in data[B])
        d = {k: data[A][k]["S40"] - data[B][k]["S40"] for k in keys}
        conds = sorted({k[1] for k in keys}); seeds = sorted({k[2] for k in keys})
        pc = [mean([v for k, v in d.items() if k[1] == c]) for c in conds]
        ps = [mean([v for k, v in d.items() if k[2] == s]) for s in seeds]
        res[t] = {"n": len(keys), "d": mean(list(d.values())), "se_conditions": se(pc), "se_seeds": se(ps),
                  "per_seed": dict(zip(seeds, ps)), "wins_ties_losses_by_condition": [sum(x > 0 for x in pc), sum(x == 0 for x in pc), sum(x < 0 for x in pc)]}
    a, b = res["beams2d"], res["heatconduction2d"]
    seeds = sorted(set(a["per_seed"]) & set(b["per_seed"]))
    res["mean2"] = {"d": (a["d"] + b["d"]) / 2, "se_conditions": math.sqrt(a["se_conditions"] ** 2 + b["se_conditions"] ** 2) / 2,
                    "se_seeds": se([(a["per_seed"][x] + b["per_seed"][x]) / 2 for x in seeds])}
    out["pairs"]["%s - %s" % (A, B)] = res

json.dump(out, open(sys.argv[1] + ".json", "w"), indent=1, default=str)
f3 = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else "%.3f" % x
md = ["| line | task | episodes | S_40 | SE conditions | SE seeds | feasible at 40 | format errors / decision | think budget reached / decision |",
      "|---|---|---|---|---|---|---|---|---|"]
for n, s in out["summary"].items():
    for t, lab in list(TASKS.items()) + [("mean2", "mean of the two")]:
        c = s[t]
        md.append("| %s | %s | %d | %s | %s | %s | %d / %d | %s | %s |" % (n, lab, c["episodes"], f3(c["S40"]), f3(c["se_conditions"]),
                  f3(c["se_seeds"]), c["feasible40"], c["episodes"], f3(c["format_error_rate"]), f3(c["think_budget_rate"])))
md += ["", "| pair | task | paired episodes | difference | SE conditions | SE seeds |", "|---|---|---|---|---|---|"]
for p, res in out["pairs"].items():
    for t, lab in list(TASKS.items()) + [("mean2", "mean of the two")]:
        c = res[t]
        md.append("| %s | %s | %s | %s | %s | %s |" % (p, lab, c.get("n", res["beams2d"]["n"] + res["heatconduction2d"]["n"]),
                  f3(c["d"]), f3(c["se_conditions"]), f3(c["se_seeds"])))
open(sys.argv[1] + ".md", "w").write("\n".join(md) + "\n")
print("\n".join(md))

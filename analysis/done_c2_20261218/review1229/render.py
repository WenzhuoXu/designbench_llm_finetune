"""Render rev_t43.py JSON into markdown tables (formatting only). usage: render.py JSON [section ...]"""
import json, re, sys

r = json.load(open(sys.argv[1]))
L = list(r["per_problem"])
P = sorted(r["per_problem"][L[0]])
short = lambda p: re.sub(r"^T[0-9a-z]+_(board_)?", "", p)
f3 = lambda x, s=False: "-" if x is None else (f"{x:+.3f}" if s else f"{x:.3f}")
out = []
want = sys.argv[2:] or ["summary", "S40", "feas", "ffc", "think", "pairs", "pairpp", "kinds", "verbs"]
nS = len(r["seeds"])
if "summary" in want:
    out += ["| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | ever feasible | median first feasible call | think at budget / decision | decisions |", "|---|---|---|---|---|---|---|---|"]
    for n, s in r["line_summary"].items():
        out.append(f"| {n} | {s['n']} | {f3(s['S40'])} ({f3(s['se_problems'])} / {f3(s['se_seeds'])}) | {s['feasible_at_B']}/{s['n']} | "
                   f"{s['ever_feasible']}/{s['n']} | {s['ffc_median']} | {f3(s['think_budget_rate'])} | {s['decisions']} |")
    out.append("")
def grid(title, fn):
    o = [title, "", "| line | " + " | ".join(short(p) for p in P) + " |", "|---" * (len(P) + 1) + "|"]
    for n in L:
        o.append(f"| {n} | " + " | ".join(fn(r["per_problem"][n][p]) for p in P) + " |")
    return o + [""]
if "S40" in want:
    out += grid(f"S_40 per problem (mean over {nS} seeds):", lambda x: f3(x["S40"]))
if "feas" in want:
    out += grid(f"Feasible at call 40 (episodes / {nS}):", lambda x: f"{x['feasible_at_B']}")
if "ffc" in want:
    out += grid("Median first feasible call over episodes that reach one (all seeds' values in brackets; None = never):",
                lambda x: f"{x['ffc_median']} ({','.join(str(v) for v in x['ffc_all'])})")
if "think" in want:
    out += grid("Think budget reached per decision (forced close / decisions):", lambda x: f"{f3(x['think_budget_rate'])}")
if "pairs" in want and r["pairs"]:
    out += ["| pair | d (se problems; se seeds) | (a) | (b) | W/L over problems |", "|---|---|---|---|---|"]
    for k, v in r["pairs"].items():
        g = lambda key: f"{f3(v[key]['mean'], True)} ({f3(v[key]['se_problems'])}; {f3(v[key]['se_seeds'])})"
        out.append(f"| {k} | {g('d')} | {g('a')} | {g('b')} | {v['W']}/{v['L']} |")
    out.append("")
if "pairpp" in want and r["pairs"]:
    out += ["Per problem pair split, d = (a) + (b), mean over seeds:", "",
            "| pair | " + " | ".join(short(p) for p in P) + " |", "|---" * (len(P) + 1) + "|"]
    for k, v in r["pairs"].items():
        out.append(f"| {k} | " + " | ".join(f"{f3(v['per_problem'][p]['d'], True)} = {f3(v['per_problem'][p]['a'], True)} + {f3(v['per_problem'][p]['b'], True)}" for p in P) + " |")
    out.append("")
if "kinds" in want:
    out += grid("Decision outcome kinds summed over seeds (refused = the environment refused the written action; malformed / unfinished = no action parsed):",
                lambda x: ", ".join(f"{k} {v}" for k, v in sorted(x["kinds"].items(), key=lambda t: -t[1])))
if "verbs" in want:
    out += grid("Actions written on charged calls before the first feasible call (all charged calls if never feasible), summed over seeds:",
                lambda x: ", ".join(f"{k} {v}" for k, v in sorted(x["verbs_before_feasible"].items(), key=lambda t: -t[1])) or "none (feasible at call 0)")
print("\n".join(out))

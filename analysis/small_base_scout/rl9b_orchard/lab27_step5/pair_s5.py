"""B minus A episode for episode (same problem and seed), from two readout JSONs (pair_t4r2.py with the labels from the environment: TITLE, A, B).
Raw quantities per pair: valid share; first feasible call (episodes where both reach one, plus the count where only one
does); feasible designs of 40; best / design0 (headroom starts); best / ordinary. Means with standard errors over pairs,
for all pairs and split by start kind (repair: design0 infeasible; headroom: design0 feasible).
  A=cs3 B=s5 TITLE="..." python pair_s5.py A_READOUT.json B_READOUT.json OUT_PREFIX"""
import os
NA, NB = os.environ.get("A", "cs3"), os.environ.get("B", "s5")
import json, math, sys
a = {(r["problem_id"], r["seed"]): r for r in json.load(open(sys.argv[1]))["rows"]}
b = {(r["problem_id"], r["seed"]): r for r in json.load(open(sys.argv[2]))["rows"]}
keys = sorted(set(a) & set(b))
def ms(x):
    x = [v for v in x if v is not None]
    if not x:
        return "-"
    m = sum(x) / len(x); se = (math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x)) if len(x) > 1 else float("nan"))
    return f"{m:+.3f} (se {se:.3f}, n {len(x)})"
def d(r1, r2, k):
    return None if r1.get(k) is None or r2.get(k) is None else r2[k] - r1[k]
L = [os.environ.get("TITLE", "# B minus A") + f", {len(keys)} pairs (problem x seed)", "",
     f"| problem | start | seed | valid share {NA} / {NB} | first feasible call {NA} / {NB} | feasible {NA} / {NB} | best/design0 {NA} / {NB} | best/ordinary {NA} / {NB} |",
     "|---|---|---|---|---|---|---|---|"]
f = lambda x, k=3: "-" if x is None else ("%.*f" % (k, x))
for k in keys:
    r1, r2 = a[k], b[k]
    L.append(f"| {k[0]} | {'headroom' if r1['design0_feasible'] else 'repair'} | {k[1]} | {f(r1['valid_share'], 2)} / {f(r2['valid_share'], 2)} | "
             f"{r1['first_feasible_call'] or 'none'} / {r2['first_feasible_call'] or 'none'} | {r1['feasible_calls']} / {r2['feasible_calls']} | "
             f"{f(r1['best_over_design0'])} / {f(r2['best_over_design0'])} | {f(r1['best_over_ordinary'])} / {f(r2['best_over_ordinary'])} |")
L += ["", f"Paired differences, {NB} minus {NA} (mean, se over pairs):", ""]
for name, sel in (("all", keys), ("repair starts", [k for k in keys if not a[k]["design0_feasible"]]),
                  ("headroom starts", [k for k in keys if a[k]["design0_feasible"]])):
    both = [k for k in sel if a[k]["first_feasible_call"] is not None and b[k]["first_feasible_call"] is not None]
    L += [f"- {name} ({len(sel)} pairs):",
          f"  - valid share {ms([d(a[k], b[k], 'valid_share') for k in sel])}",
          f"  - first feasible call {ms([b[k]['first_feasible_call'] - a[k]['first_feasible_call'] for k in both])}; "
          f"feasible in {NA} only {sum(a[k]['first_feasible_call'] is not None and b[k]['first_feasible_call'] is None for k in sel)}, "
          f"in {NB} only {sum(a[k]['first_feasible_call'] is None and b[k]['first_feasible_call'] is not None for k in sel)}",
          f"  - feasible designs of 40 {ms([d(a[k], b[k], 'feasible_calls') for k in sel])}",
          f"  - best / design0 {ms([d(a[k], b[k], 'best_over_design0') for k in sel])}",
          f"  - best / ordinary {ms([d(a[k], b[k], 'best_over_ordinary') for k in sel])}",
          f"  - best below {NA}'s best in {sum((b[k]['best'] is not None) and (a[k]['best'] is None or b[k]['best'] < a[k]['best']) for k in sel)} of {len(sel)}"]
open(sys.argv[3] + ".md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

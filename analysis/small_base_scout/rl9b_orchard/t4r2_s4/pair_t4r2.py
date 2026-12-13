"""Step-4 minus cs3 on T4 v4.2 held-out, episode for episode (same problem and seed), from the two readout JSONs.
Raw quantities per pair: valid share; first feasible call (episodes where both reach one, plus the count where only one
does); feasible designs of 40; best / design0 (headroom starts); best / ordinary. Means with standard errors over pairs,
for all pairs and split by start kind (repair: design0 infeasible; headroom: design0 feasible).
  python pair_t4r2.py CS3_READOUT.json S4_READOUT.json OUT_PREFIX"""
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
L = [f"# lab27 step 4 minus cs3 on T4 v4.2 held-out (rev2), {len(keys)} pairs (problem x seed)", "",
     "| problem | start | seed | valid share cs3 / s4 | first feasible call cs3 / s4 | feasible cs3 / s4 | best/design0 cs3 / s4 | best/ordinary cs3 / s4 |",
     "|---|---|---|---|---|---|---|---|"]
f = lambda x, k=3: "-" if x is None else ("%.*f" % (k, x))
for k in keys:
    r1, r2 = a[k], b[k]
    L.append(f"| {k[0]} | {'headroom' if r1['design0_feasible'] else 'repair'} | {k[1]} | {f(r1['valid_share'], 2)} / {f(r2['valid_share'], 2)} | "
             f"{r1['first_feasible_call'] or 'none'} / {r2['first_feasible_call'] or 'none'} | {r1['feasible_calls']} / {r2['feasible_calls']} | "
             f"{f(r1['best_over_design0'])} / {f(r2['best_over_design0'])} | {f(r1['best_over_ordinary'])} / {f(r2['best_over_ordinary'])} |")
L += ["", "Paired differences, step 4 minus cs3 (mean, se over pairs):", ""]
for name, sel in (("all", keys), ("repair starts", [k for k in keys if not a[k]["design0_feasible"]]),
                  ("headroom starts", [k for k in keys if a[k]["design0_feasible"]])):
    both = [k for k in sel if a[k]["first_feasible_call"] is not None and b[k]["first_feasible_call"] is not None]
    L += [f"- {name} ({len(sel)} pairs):",
          f"  - valid share {ms([d(a[k], b[k], 'valid_share') for k in sel])}",
          f"  - first feasible call {ms([b[k]['first_feasible_call'] - a[k]['first_feasible_call'] for k in both])}; "
          f"feasible in cs3 only {sum(a[k]['first_feasible_call'] is not None and b[k]['first_feasible_call'] is None for k in sel)}, "
          f"in s4 only {sum(a[k]['first_feasible_call'] is None and b[k]['first_feasible_call'] is not None for k in sel)}",
          f"  - feasible designs of 40 {ms([d(a[k], b[k], 'feasible_calls') for k in sel])}",
          f"  - best / design0 {ms([d(a[k], b[k], 'best_over_design0') for k in sel])}",
          f"  - best / ordinary {ms([d(a[k], b[k], 'best_over_ordinary') for k in sel])}",
          f"  - best below cs3's best in {sum((b[k]['best'] is not None) and (a[k]['best'] is None or b[k]['best'] < a[k]['best']) for k in sel)} of {len(sel)}"]
open(sys.argv[3] + ".md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

"""read_d1.py SCORE_DIR TABLES_DIR LINE STEP: the held-out reading of a training stage of the review of 12-29 in one JSON and on stdout.
Paired differences LINE - reference, seed k with seed k: mean over problems of the problem's mean over its seeds, (se over problems; se over the per-seed
means), total / (a) / (b). T4_finished: the v4.2 scorer's stage reading (score_<name>.json); every other set: raw S_40 of pair3_LINE_vs_<ref>_<SET>.json,
with each line alone and its feasible episodes per problem. think_at_budget: think_<SET>.txt, share of decisions. A set without its table is named in `missing`."""
import importlib.util
import json
import os
import re
import sys

d, tab, line, step = sys.argv[1:5]
arm = f"{line}g{step}"
spec = importlib.util.spec_from_file_location("t4d1_score_kit", os.path.join(d, "t4d1_score.py"))
SC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SC)
SCORED = {"fcr1g17": "fcr1g17x9", "cs3": "cs3x9", "tlc17b": "tlc17bg112"}      # names of the T4 scorer (tlc17b: seeds 0-2)
SETS = ("T1pub", "T1pub_s0-2", "T4", "T4_s0-2", "T2pub", "T2pub_s0-2", "T3")


def stat(rows):                                       # [(problem, seed, value)]
    by_p, by_s = {}, {}
    for p, s, v in rows:
        by_p.setdefault(p, []).append(v)
        by_s.setdefault(s, []).append(v)
    pm, sm = [SC.mean(v) for v in by_p.values()], [SC.mean(v) for v in by_s.values()]
    return {"mean": SC.mean(pm), "se_problems": SC.se(pm), "se_seeds": SC.se(sm), "problems": len(pm), "pairs": len(rows)}


out = {"line": line, "step": int(step), "vs": {}, "lines": {}, "think_at_budget": {}, "missing": []}
for ref in ("fcr1g17", "cs3", "tlc17b"):
    v = out["vs"][ref] = {}
    try:
        A = json.load(open(os.path.join(d, f"score_{arm}.json")))
        R = {(e["problem_id"], e["seed"]): e for e in json.load(open(os.path.join(d, f"score_{SCORED[ref]}.json")))}
        sp = [(e["problem_id"], e["seed"], SC.split(e, R[(e["problem_id"], e["seed"])], "stage")) for e in A if (e["problem_id"], e["seed"]) in R]
        v["T4_finished"] = {k: stat([(p, s, x[i]) for p, s, x in sp]) for i, k in enumerate(("total", "a", "b"))}
    except (OSError, KeyError, ValueError) as e:
        out["missing"].append(f"T4_finished vs {ref}: {e!r}"[:200])
    for F in SETS:
        if ref == "tlc17b" and F in ("T4", "T2pub"):
            continue
        try:
            j = json.load(open(os.path.join(tab, f"pair3_{line}_vs_{ref}_{F}.json")))
            c = j["pairs"][line]["cells"]
            c = c.get("all") or c[next(iter(c))]
            v[F] = {k: {q: c[k2][q] for q in ("mean", "se_problems", "se_seeds")} for k, k2 in (("total", "d"), ("a", "a"), ("b", "b"))}
            v[F]["problems"], v[F]["seeds"] = c["n"], len(j["seeds"])
            for nm, r in j["lines"].items():
                out["lines"].setdefault(F, {})[nm] = r
        except (OSError, KeyError, ValueError, TypeError) as e:
            out["missing"].append(f"{F} vs {ref}: {e!r}"[:200])
for F in SETS:
    try:
        t = open(os.path.join(tab, f"think_{F}.txt")).read()
        t = t[t.index(f"== {line}:"):]
        m = re.search(r"^\s+all\s+decisions\s+(\d+) \| budget [\d.]+ \((\d+)\)", t, re.M)
        out["think_at_budget"][F] = int(m.group(2)) / int(m.group(1))
    except (OSError, ValueError, AttributeError) as e:
        out["missing"].append(f"think {F}: {e!r}"[:200])
json.dump(out, open(os.path.join(tab, f"READING_{line}.json"), "w"), indent=1)
print(f"# {line} (step {step}), held-out, paired; mean (se problems; se seeds)")
print("| set | against | seeds | total | (a) | (b) |\n|---|---|---|---|---|---|")
for ref, v in out["vs"].items():
    for F, r in v.items():
        f = lambda s: "%+.4f (%.4f; %.4f)" % (s["mean"], s["se_problems"], s["se_seeds"])      # noqa: E731
        print(f"| {F} | {ref} | {r.get('seeds', '%d pairs' % r['total'].get('pairs', 0))} | {f(r['total'])} | {f(r['a'])} | {f(r['b'])} |")
print("\n| set | line | S_40 | feasible | per problem |\n|---|---|---|---|---|")
for F, L in out["lines"].items():
    for nm, r in L.items():
        print(f"| {F} | {nm} | {r['S_B']:.4f} | {r['feasible_B']}/{r['n']} | " + (", ".join(f"{p} {a}/{b}" for p, (a, b) in r["feasible_by_problem"].items()) if F.startswith("T1pub") else "-") + " |")
print("\nthink at budget:", {k: round(x, 4) for k, x in out["think_at_budget"].items()})
print("missing:", out["missing"])

#!/usr/bin/env python3
"""paired_c2.py : paired differences between two lines' criterion-2 tables (score_c2.py output), and T3 end mass over the
reference mass.

usage: paired_c2.py PROBLEMS.jsonl OUT.json PAIR... [--mass TABLE...]
  PAIR = LABEL=A.json-B.json : difference A - B per (problem, seed) on q40_raw and q40_fin (both tables must hold the
         same cells; an unmatched cell stops the pair, no cell is filled in),
         mean, SE over problems (sd of per-problem mean differences / sqrt(n)) and SE over seeds (same over seeds).
  --mass TABLE... : per table, end objective / witnesses_private.better.objective (the stored reference, reference_class
         in the problem file) for raw and finished, median and mean over episodes that hold a feasible design.
"""
import json, statistics, sys
from collections import defaultdict


def se(xs):
    return statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan")


def eps(path):
    return {(e["problem_id"], int(e["seed"])): e for e in json.load(open(path))["episodes"]}


def paired(a, b):
    """done_c2 12-27: both tables must hold the same (problem, seed) cells, each with a q value; no cell is filled in.
    (An episode with no feasible design is a cell with q 0 by score_c2's rule, not a missing cell.)"""
    A, B = eps(a), eps(b)
    only_a, only_b = sorted(set(A) - set(B)), sorted(set(B) - set(A))
    no_q = [(t, k) for t, E in (("A", A), ("B", B)) for k, e in E.items() if e.get("q40_raw") is None or e.get("q40_fin") is None]
    if only_a or only_b or no_q:
        sys.exit(f"unmatched cells, no pair written: {a} - {b}: only A {only_a}, only B {only_b}, without q {no_q}")
    keys = sorted(A)
    out = {"n": len(keys), "pairs_used": len(keys), "only_a": 0, "only_b": 0}
    for q in ("q40_raw", "q40_fin"):
        d = {k: A[k][q] - B[k][q] for k in keys}
        byp, bys = defaultdict(list), defaultdict(list)
        for (p, s), v in d.items():
            byp[p].append(v); bys[s].append(v)
        out[q] = {"diff": statistics.mean(d.values()),
                  "se_problems": se([statistics.mean(v) for v in byp.values()]),
                  "se_seeds": se([statistics.mean(v) for v in bys.values()])}
    return out


def mass(table, ref):
    r = {"raw": [], "fin": []}
    for e in json.load(open(table))["episodes"]:
        b = ref[e["problem_id"]]
        for k in r:
            if e.get(k) is not None:
                r[k].append(e[k] / b)
    return {k: {"n": len(v), "median": statistics.median(v), "mean": statistics.mean(v)} if v else None for k, v in r.items()}


def main():
    args = sys.argv[1:]
    probf, outf = args[:2]
    rest = args[2:]
    pairs, tables = rest, []
    if "--mass" in rest:
        i = rest.index("--mass"); pairs, tables = rest[:i], rest[i + 1:]
    ref = {}
    for l in open(probf):
        p = json.loads(l)
        ref[p["problem_id"]] = p["witnesses_private"]["better"]["objective"]
    res = {"pairs": {}, "mass": {}}
    for pr in pairs:
        label, spec = pr.split("=", 1)
        a, b = spec.split("-", 1)
        res["pairs"][label] = r = paired(a, b)
        print("%-28s n %d  raw %+.3f (%.3f/%.3f)  fin %+.3f (%.3f/%.3f)" % (
            label, r["n"], r["q40_raw"]["diff"], r["q40_raw"]["se_problems"], r["q40_raw"]["se_seeds"],
            r["q40_fin"]["diff"], r["q40_fin"]["se_problems"], r["q40_fin"]["se_seeds"]))
    for t in tables:
        res["mass"][t] = m = mass(t, ref)
        print("%-28s " % t + "  ".join("%s n %d median %.3f mean %.3f" % (k, v["n"], v["median"], v["mean"])
                                         for k, v in m.items() if v))
    json.dump(res, open(outf, "w"), indent=1)


if __name__ == "__main__":
    main()

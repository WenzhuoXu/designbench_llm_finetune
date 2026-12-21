#!/usr/bin/env python3
"""sb_table.py : raw S_B row per base model and family, from the episode footers of the measurement cells.

Usage: python3 sb_table.py OUT_PREFIX LABEL=EPISODE_ROOT[:MODEL_DIR] ...
  EPISODE_ROOT holds episodes_<FAM>/<MODEL_DIR>/<problem>__s<seed>.jsonl (as measure_base.sh writes them).
Per family: S_B mean over episodes, SE over problems (sd of per-problem means / sqrt(n_problems)),
SE over seeds (sd of per-seed means / sqrt(n_seeds)), feasible rate at B (q_B > 0), n episodes.
Writes OUT_PREFIX.json and OUT_PREFIX.md.
"""
import json, os, statistics, sys
from collections import defaultdict

FAMS = ("T1pub", "T2pub", "T3", "T4")


def se(xs):
    return statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan")


def footer(path):
    last = None
    with open(path) as f:
        for line in f:
            if line.strip():
                last = line
    d = json.loads(last)
    return d if d.get("type") == "footer" else None


def family_row(edir):
    by_p, by_s, feas, n = defaultdict(list), defaultdict(list), 0, 0
    for fn in sorted(os.listdir(edir)):
        if not fn.endswith(".jsonl"):
            continue
        ft = footer(os.path.join(edir, fn))
        if ft is None:
            continue
        prob, seed = fn[:-6].rsplit("__s", 1)
        sc = ft["score"]
        by_p[prob].append(sc["S_B"])
        by_s[seed].append(sc["S_B"])
        feas += sc["q_B"] > 0
        n += 1
    if not n:
        return None
    allv = [v for vs in by_p.values() for v in vs]
    return {"n_episodes": n, "n_problems": len(by_p), "n_seeds": len(by_s),
            "S_B": statistics.mean(allv),
            "se_problems": se([statistics.mean(v) for v in by_p.values()]),
            "se_seeds": se([statistics.mean(v) for v in by_s.values()]),
            "feasible_B": feas, "feasible_rate_B": feas / n}


def main():
    out, rows = sys.argv[1], {}
    for arg in sys.argv[2:]:
        label, spec = arg.split("=", 1)
        root, _, mdir = spec.partition(":")
        rows[label] = {}
        for fam in FAMS:
            base = os.path.join(root, f"episodes_{fam}")
            sub = mdir or (os.listdir(base)[0] if os.path.isdir(base) else "")
            edir = os.path.join(base, sub)
            rows[label][fam] = family_row(edir) if os.path.isdir(edir) else None
    json.dump(rows, open(out + ".json", "w"), indent=1)
    md = ["| line | family | n | S_B | SE problems | SE seeds | feasible at B |", "|---|---|---|---|---|---|---|"]
    for label, fams in rows.items():
        for fam, r in fams.items():
            if r is None:
                md.append(f"| {label} | {fam} | 0 | not measured | | | |")
            else:
                md.append(f"| {label} | {fam} | {r['n_episodes']} | {r['S_B']:.3f} | {r['se_problems']:.3f} | "
                          f"{r['se_seeds']:.3f} | {r['feasible_B']}/{r['n_episodes']} ({r['feasible_rate_B']:.2f}) |")
    open(out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

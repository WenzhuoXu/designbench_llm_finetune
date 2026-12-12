"""lab27 step 3 table (coordinator 12-12 12:30): t4pair.py with several arms against one reference, three seeds paired.

Every arm (--arm NAME=GLOB_WITH_{k}, repeated; here lab27s3 = the step-3 episodes of stage 77 and lab27s2 = step 2's stored
episodes) is paired seed k with seed k against the reference (cs3's stored three-seed episodes) on the problems that all
arms and the reference have at every seed. Per arm the numbers are exactly t4pair.py's (readout_d.episode, split_ab, the
same cells, se_problems and se_seeds, discrete edits); this script only puts the arms side by side in one table.

  PYTHONPATH=<harness>:<seed3>:<this dir> $DOPT_PY t4pair3.py --ref 'GLOB_WITH_{k}' --arm 'A=GLOB_WITH_{k}' \
      --arm 'B=GLOB_WITH_{k}' --problems F --drop T4_board_0044 --out PREFIX
"""
from __future__ import annotations

import argparse
import json

from readout_d import ms, split_ab
from readout_seed3 import mean, se_of
from t4pair import EK, SEEDS, f3, load, pm


def pair(R, X, cells, P):
    ab = {(k, p): split_ab(X[k][p], R[k][p]) for k in SEEDS for p in P}
    out = {"cells": {}, "edits": {}, "per_problem": {}}
    for c, ss in cells:
        r = {"n": len(ss), "per_seed": {}}
        for k in SEEDS:
            d = [X[k][p]["S_B"] - R[k][p]["S_B"] for p in ss]
            r["per_seed"][k] = {"arm": ms([X[k][p]["S_B"] for p in ss])[0], "ref": ms([R[k][p]["S_B"] for p in ss])[0],
                                "d": ms(d), "a": ms([ab[k, p][0] for p in ss]), "b": ms([ab[k, p][1] for p in ss]),
                                "W": sum(1 for v in d if v > 1e-12), "L": sum(1 for v in d if v < -1e-12),
                                "both_at0": sum(1 for p in ss if ab[k, p][2] == 0),
                                "one_never": sum(1 for p in ss if ab[k, p][2] > X[k][p]["B"])}
        for key, fn in (("d", lambda k, p: X[k][p]["S_B"] - R[k][p]["S_B"]), ("a", lambda k, p: ab[k, p][0]),
                        ("b", lambda k, p: ab[k, p][1])):
            pp = [mean([fn(k, p) for k in SEEDS]) for p in ss]
            m, se, n = ms(pp)
            r[key] = {"mean": m, "se_problems": se, "se_seeds": se_of([r["per_seed"][k][key][0] for k in SEEDS]),
                      "W": sum(1 for v in pp if v > 1e-12), "L": sum(1 for v in pp if v < -1e-12)}
        r["arm"] = mean([mean([X[k][p]["S_B"] for k in SEEDS]) for p in ss])
        r["ref"] = mean([mean([R[k][p]["S_B"] for k in SEEDS]) for p in ss])
        out["cells"][c] = r
        out["edits"][c] = {
            "arm": {k: {e: ms([float(X[j][p][e]) for j in (list(SEEDS) if k == "pooled" else [k]) for p in ss])
                        for e in EK} for k in list(SEEDS) + ["pooled"]},
            "diff": {e: ms([mean([X[k][p][e] - R[k][p][e] for k in SEEDS]) for p in ss]) for e in EK}}
    for p in P:
        s = {k: {"arm": X[k][p]["S_B"], "d": X[k][p]["S_B"] - R[k][p]["S_B"], "a": ab[k, p][0], "b": ab[k, p][1],
                 "Fb": ab[k, p][2], "ffc": X[k][p]["ffc"], "edits": {e: X[k][p][e] for e in EK}} for k in SEEDS}
        out["per_problem"][p] = {"seeds": s,
                                 "mean": {key: mean([s[k][key] for k in SEEDS]) for key in ("arm", "d", "a", "b")},
                                 "edits_mean": {e: mean([s[k]["edits"][e] for k in SEEDS]) for e in EK}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-name", default="cs3")
    ap.add_argument("--arm", action="append", required=True, help="NAME=GLOB_WITH_{k}")
    ap.add_argument("--problems", required=True)
    ap.add_argument("--drop", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = {}
    for line in open(a.problems, encoding="utf-8"):
        if line.strip():
            p = json.loads(line)
            prob[p["problem_id"]] = p
    bad = []
    R = load(a.ref, prob, bad)
    arms = [s.split("=", 1) for s in a.arm]
    X = {nm: load(g, prob, bad) for nm, g in arms}
    P = sorted(set(prob).intersection(*[set(R[k]) for k in SEEDS], *[set(X[nm][k]) for nm in X for k in SEEDS]))
    cells = [("all", P)]
    if a.drop and a.drop in P:
        cells.append((f"w/o {a.drop}", [p for p in P if p != a.drop]))
    res = {"ref": a.ref_name, "arms": [nm for nm, _ in arms], "globs": {a.ref_name: a.ref, **dict(arms)},
           "problems_file": a.problems, "n_problems_file": len(prob), "paired": P, "missing": sorted(set(prob) - set(P)),
           "excluded_files": bad,
           "B": sorted({E[k][p]["B"] for E in [R] + list(X.values()) for k in SEEDS for p in P}),
           "ref_S_B": {p: {k: R[k][p]["S_B"] for k in SEEDS} for p in P},
           "ref_ffc": {p: {k: R[k][p]["ffc"] for k in SEEDS} for p in P},
           "ref_edits": {c: {k: {e: ms([float(R[j][p][e]) for j in (list(SEEDS) if k == "pooled" else [k]) for p in ss])
                                 for e in EK} for k in list(SEEDS) + ["pooled"]} for c, ss in cells},
           "ref_edits_mean": {p: {e: mean([R[k][p][e] for k in SEEDS]) for e in EK} for p in P},
           "pairs": {nm: pair(R, X[nm], cells, P) for nm in X}}
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, a.out + ".md")
    print(json.dumps({"paired": len(P), "missing": res["missing"], "excluded": len(bad), "B": res["B"],
                      **{nm: {c: {key: round(q["cells"][c][key]["mean"], 4) for key in ("d", "a", "b")}
                              for c in q["cells"]} for nm, q in res["pairs"].items()}}))


def write_md(res, path):
    ref, arms, PR = res["ref"], res["arms"], res["pairs"]
    L = [f"# {', '.join(arms)} - {ref} on held-out T4, three seeds paired (seed k with seed k)", "",
         f"Problem file `{res['problems_file']}` ({res['n_problems_file']} problems); paired {len(res['paired'])} "
         f"(problems every arm and {ref} have at every seed); missing {res['missing'] or 'none'}; excluded files "
         f"(failed or seed mismatch) {len(res['excluded_files'])}; B {res['B']}.", ""]
    L += [f"- {nm}: `{res['globs'][nm]}`" for nm in [*arms, ref]]
    L += ["", "Record scale (T4 log). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on "
          "plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - " + ref + ". Definitions "
          "in t4pair.py.", "",
          "## 1. Per seed (mean over problems, se over problems)", "",
          f"| cell (n) | arm | seed | arm S_B | {ref} S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | "
          "one never feasible |", "|---" * 10 + "|"]
    for c in PR[arms[0]]["cells"]:
        for nm in arms:
            r = PR[nm]["cells"][c]
            for k, q in r["per_seed"].items():
                L.append(f"| {c} ({r['n']}) | {nm} | {k} | {f3(q['arm'])} | {f3(q['ref'])} | {pm(q['d'])} {q['W']}/{q['L']} | "
                         f"{pm(q['a'])} | {pm(q['b'])} | {q['both_at0']} | {q['one_never']} |")
            L.append(f"| {c} ({r['n']}) | {nm} | mean over seeds (se_problems; se_seeds) | {f3(r['arm'])} | {f3(r['ref'])} | "
                     + " | ".join(f"{f3(r[key]['mean'], sign=True)} ({f3(r[key]['se_problems'])}; {f3(r[key]['se_seeds'])})"
                                  + (f" {r[key]['W']}/{r[key]['L']}" if key == "d" else "") for key in ("d", "a", "b"))
                     + " | | |")
    hdr = " | ".join(f"{nm} S_B | {nm} d | {nm} (a) | {nm} (b) | {nm} Fb" for nm in arms)
    L += ["", "## 2. Per problem and seed", "",
          f"| problem | seed | {ref} S_B | {hdr} | first feasible call {' / '.join([*arms, ref])} |",
          "|---" * (4 + 5 * len(arms)) + "|"]
    for p in res["paired"]:
        for k in SEEDS:
            cols = " | ".join(f"{f3(q['arm'])} | {f3(q['d'], sign=True)} | {f3(q['a'], sign=True)} | {f3(q['b'], sign=True)} | "
                              f"{q['Fb']}" for q in [PR[nm]["per_problem"][p]["seeds"][k] for nm in arms])
            ffc = " / ".join([str(PR[nm]["per_problem"][p]["seeds"][k]["ffc"]) for nm in arms] + [str(res["ref_ffc"][p][k])])
            L.append(f"| {p} | {k} | {f3(res['ref_S_B'][p][k])} | {cols} | {ffc} |")
        cols = " | ".join(f"{f3(m['arm'])} | {f3(m['d'], sign=True)} | {f3(m['a'], sign=True)} | {f3(m['b'], sign=True)} | "
                          for m in [PR[nm]["per_problem"][p]["mean"] for nm in arms])
        L.append(f"| {p} | mean | {f3(mean([res['ref_S_B'][p][k] for k in SEEDS]))} | {cols} | |")
    L += ["", "## 3. Discrete edits per episode (charged calls 1..B with a design, against the parent design)", "",
          "sheets = spreader layout changed; rotations = a component's rotation changed; feasible = the evaluated design "
          "is feasible. Mean per episode (se over episodes); diff = per problem mean over seeds of the paired "
          f"arm - {ref} episode difference, se over problems.", "",
          "| cell | arm | seed | sheet edits | feasible sheet edits | rotation edits | feasible rotation edits | "
          "designs | feasible designs |", "|---" * 9 + "|"]
    for c in PR[arms[0]]["edits"]:
        for nm in arms:
            for k, q in PR[nm]["edits"][c]["arm"].items():
                L.append(f"| {c} | {nm} | {k} | " + " | ".join(pm(q[e], 2, False) for e in EK) + " |")
        for k, q in res["ref_edits"][c].items():
            L.append(f"| {c} | {ref} | {k} | " + " | ".join(pm(q[e], 2, False) for e in EK) + " |")
        for nm in arms:
            L.append(f"| {c} | diff {nm} - {ref} | pooled | " + " | ".join(pm(PR[nm]["edits"][c]["diff"][e], 2) for e in EK) + " |")
    L += ["", "### per problem, mean over seeds (feasible sheet edits / feasible rotation edits per episode)", "",
          "| problem | " + " | ".join(f"{nm} sheets" for nm in [*arms, ref]) + " | "
          + " | ".join(f"{nm} rotations" for nm in [*arms, ref]) + " |", "|---" * (1 + 2 * (len(arms) + 1)) + "|"]
    for p in res["paired"]:
        em = [PR[nm]["per_problem"][p]["edits_mean"] for nm in arms] + [res["ref_edits_mean"][p]]
        L.append(f"| {p} | " + " | ".join(f3(e["sheet_feas"], 2) for e in em) + " | "
                 + " | ".join(f3(e["rot_feas"], 2) for e in em) + " |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

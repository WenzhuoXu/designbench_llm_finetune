"""lab27 step 2 against cs3 on held-out T4, three seeds paired (coordinator 12-12 11:15). CPU only, stored episodes.

Seed k of lab27s2 is paired with seed k of cs3 (k = 0, 1, 2) on every problem of the held-out T4 file (heldout_rev2.jsonl,
the file of cs3's three-seed readout). Per episode q, S_B and the first feasible call come from readout_d.episode
(dopt.score.trajectory against the problem file's own objective, T4 log; S_B = .7 mean(q_1..q_B) + .3 q_B). The split
is readout_d.split_ab: with Fb = the later of the two first feasible calls, (a) = calls 1..Fb-1, (b) = calls Fb..B plus
the .3 final term; when either arm is never feasible by B, Fb = B + 1 and the whole difference, final term included,
is (a). d = a + b = the S_B difference.

Cells: all problems of the file; the same without T4_board_0044 (dropped as in cs3's readout).
Per cell and seed k: mean over problems of d_k, a_k, b_k (se over problems). Over seeds: per problem the mean over k,
then the mean over problems (se_problems = sd over problems / sqrt(n)); se_seeds = sd over the three per-seed cell
means / sqrt(3).
Per problem: each seed's S_B for both arms, d, a, b, Fb and both first feasible calls.

Discrete edits per episode: charged calls 1..B that produced a design (a node), compared with their parent design.
  sheets    = the spreader layout (which cells carry a sheet, and of what) differs from the parent's;
  rotations = some component's rotation differs from the parent's.
Counted as calls with such an edit, and as those whose evaluated design is feasible (result.feasible).

  PYTHONPATH=<harness>:<seed3>:<this dir> $DOPT_PY t4pair.py --ref 'GLOB_WITH_{k}' --arm 'GLOB_WITH_{k}' \
      --problems F --drop T4_board_0044 --out PREFIX
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from dopt.replay import read_log
from readout_d import episode, ms, split_ab
from readout_seed3 import mean, per_decision, se_of

SEEDS = (0, 1, 2)
EK = ("sheet", "sheet_feas", "rot", "rot_feas", "designs", "designs_feas")


def edits(path, B):
    recs = read_log(path)[0]
    nodes = {}
    for r in recs:
        nd = r.get("node") if r.get("type") in ("supplied", "decision") else None
        if nd and nd.get("id") is not None:
            nodes[nd["id"]] = nd
    out = dict.fromkeys(EK, 0)
    for r in recs:
        if r.get("type") != "decision" or not r.get("node"):
            continue
        o = r["outcome"]
        if not o.get("charged") or o.get("call") is None or int(o["call"]) > B:
            continue
        nd = r["node"]
        par = nodes.get(nd.get("parent"))
        d1 = nd.get("design") or {}
        feas = bool((nd.get("result") or {}).get("feasible"))
        out["designs"] += 1
        out["designs_feas"] += feas
        if par is None:
            continue
        d0 = par.get("design") or {}
        if d0.get("spreader") != d1.get("spreader"):
            out["sheet"] += 1
            out["sheet_feas"] += feas
        c0, c1 = d0.get("components") or {}, d1.get("components") or {}
        if any(c in c0 and len(c0[c]) > 2 and len(c1[c]) > 2 and c0[c][2] != c1[c][2] for c in c1):
            out["rot"] += 1
            out["rot_feas"] += feas
    return out


def load(pat, prob, bad):
    E = {}
    for k in SEEDS:
        E[k] = {}
        for fn in sorted(glob.glob(pat.format(k=k))):
            pid = os.path.basename(fn).split("__")[0]
            if pid not in prob:
                continue
            pdc = per_decision(fn)
            if pdc["failed"] or int(pdc["seed_hdr"]) != k:
                bad.append({"file": fn, "failed": pdc["failed"], "seed_hdr": pdc["seed_hdr"]})
                continue
            e = episode(fn, prob[pid])
            e.update(edits(fn, e["B"]))
            e["file"] = fn
            E[k][pid] = e
    return E


def f3(x, n=3, sign=False):
    if x is None:
        return "–"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def pm(t, n=3, sign=True):
    return f"{f3(t[0], n, sign)} ({f3(t[1], n)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--ref-name", default="cs3")
    ap.add_argument("--arm-name", default="lab27s2")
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
    R, X = load(a.ref, prob, bad), load(a.arm, prob, bad)
    P = sorted(set(prob).intersection(*[set(R[k]) for k in SEEDS], *[set(X[k]) for k in SEEDS]))
    missing = sorted(set(prob) - set(P))
    cells = [("all", P)]
    if a.drop and a.drop in P:
        cells.append((f"w/o {a.drop}", [p for p in P if p != a.drop]))
    B = sorted({E[k][p]["B"] for E in (R, X) for k in SEEDS for p in P})
    ab = {(k, p): split_ab(X[k][p], R[k][p]) for k in SEEDS for p in P}
    res = {"ref": a.ref_name, "arm": a.arm_name, "globs": {a.ref_name: a.ref, a.arm_name: a.arm},
           "problems_file": a.problems, "n_problems_file": len(prob), "paired": P, "missing": missing,
           "excluded_files": bad, "B": B, "cells": {}, "per_problem": {}, "edits": {}}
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
        res["cells"][c] = r
        ed = {}
        for nm, E in ((a.arm_name, X), (a.ref_name, R)):
            ed[nm] = {}
            for k in list(SEEDS) + ["pooled"]:
                ks = list(SEEDS) if k == "pooled" else [k]
                ed[nm][k] = {e: ms([float(E[j][p][e]) for j in ks for p in ss]) for e in EK}
        ed["diff"] = {e: ms([mean([X[k][p][e] - R[k][p][e] for k in SEEDS]) for p in ss]) for e in EK}
        res["edits"][c] = ed
    for p in P:
        res["per_problem"][p] = {
            "seeds": {k: {"arm": X[k][p]["S_B"], "ref": R[k][p]["S_B"], "d": X[k][p]["S_B"] - R[k][p]["S_B"],
                          "a": ab[k, p][0], "b": ab[k, p][1], "Fb": ab[k, p][2], "ffc_arm": X[k][p]["ffc"],
                          "ffc_ref": R[k][p]["ffc"], "edits_arm": {e: X[k][p][e] for e in EK},
                          "edits_ref": {e: R[k][p][e] for e in EK}} for k in SEEDS}}
        s = res["per_problem"][p]["seeds"]
        res["per_problem"][p]["mean"] = {key: mean([s[k][key] for k in SEEDS]) for key in ("arm", "ref", "d", "a", "b")}
        res["per_problem"][p]["edits_mean"] = {
            nm: {e: mean([s[k]["edits_" + w][e] for k in SEEDS]) for e in EK} for nm, w in ((a.arm_name, "arm"),
                                                                                         (a.ref_name, "ref"))}
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, a.out + ".md")
    print(json.dumps({"paired": len(P), "missing": missing, "excluded": len(bad), "B": B,
                      **{c: {"d": round(res["cells"][c]["d"]["mean"], 4), "a": round(res["cells"][c]["a"]["mean"], 4),
                             "b": round(res["cells"][c]["b"]["mean"], 4)} for c in res["cells"]}}))


def write_md(res, path):
    x, ref = res["arm"], res["ref"]
    L = [f"# {x} - {ref} on held-out T4, three seeds paired (seed k with seed k)", "",
         f"Problem file `{res['problems_file']}` ({res['n_problems_file']} problems); paired {len(res['paired'])}; "
         f"missing {res['missing'] or 'none'}; excluded files (failed or seed mismatch) {len(res['excluded_files'])}; "
         f"B {res['B']}.", "",
         f"- {x}: `{res['globs'][x]}`", f"- {ref}: `{res['globs'][ref]}`", "",
         "Record scale (T4 log). (a) = calls before both arms are feasible; (b) = calls from then on plus the .3 final "
         "term (to (a) when one arm is never feasible by B). d = a + b. Definitions in the script docstring.", "",
         "## 1. Per seed (mean over problems, se over problems)", "",
         f"| cell (n) | seed | {x} S_B | {ref} S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | "
         "one never feasible |", "|---" * 9 + "|"]
    for c, r in res["cells"].items():
        for k, q in r["per_seed"].items():
            L.append(f"| {c} ({r['n']}) | {k} | {f3(q['arm'])} | {f3(q['ref'])} | {pm(q['d'])} {q['W']}/{q['L']} | "
                     f"{pm(q['a'])} | {pm(q['b'])} | {q['both_at0']} | {q['one_never']} |")
        L.append(f"| {c} ({r['n']}) | mean over seeds (se_problems; se_seeds) | {f3(r['arm'])} | {f3(r['ref'])} | "
                 + " | ".join(f"{f3(r[key]['mean'], sign=True)} ({f3(r[key]['se_problems'])}; {f3(r[key]['se_seeds'])})"
                              + (f" {r[key]['W']}/{r[key]['L']}" if key == "d" else "") for key in ("d", "a", "b"))
                 + " | | |")
    L += ["", "## 2. Per problem and seed", "",
          f"| problem | seed | {x} S_B | {ref} S_B | d | (a) | (b) | Fb | first feasible call {x} / {ref} |",
          "|---" * 9 + "|"]
    for p, r in res["per_problem"].items():
        for k, q in r["seeds"].items():
            L.append(f"| {p} | {k} | {f3(q['arm'])} | {f3(q['ref'])} | {f3(q['d'], sign=True)} | {f3(q['a'], sign=True)} | "
                     f"{f3(q['b'], sign=True)} | {q['Fb']} | {q['ffc_arm']} / {q['ffc_ref']} |")
        m = r["mean"]
        L.append(f"| {p} | mean | {f3(m['arm'])} | {f3(m['ref'])} | {f3(m['d'], sign=True)} | {f3(m['a'], sign=True)} | "
                 f"{f3(m['b'], sign=True)} | | |")
    L += ["", "## 3. Discrete edits per episode (charged calls 1..B with a design, against the parent design)", "",
          "sheets = spreader layout changed; rotations = a component's rotation changed; feasible = the evaluated design "
          "is feasible. Mean per episode (se over episodes); diff = per problem mean over seeds of the paired "
          f"{x} - {ref} episode difference, se over problems.", "",
          "| cell | arm | seed | sheet edits | feasible sheet edits | rotation edits | feasible rotation edits | "
          "designs | feasible designs |", "|---" * 9 + "|"]
    for c, ed in res["edits"].items():
        for nm in (x, ref):
            for k, q in ed[nm].items():
                L.append(f"| {c} | {nm} | {k} | " + " | ".join(pm(q[e], 2, False) for e in EK) + " |")
        L.append(f"| {c} | diff {x} - {ref} | pooled | " + " | ".join(pm(ed["diff"][e], 2) for e in EK) + " |")
    L += ["", "### per problem, mean over seeds (feasible sheet edits / feasible rotation edits per episode)", "",
          f"| problem | {x} sheets | {ref} sheets | {x} rotations | {ref} rotations |", "|---|---|---|---|---|"]
    for p, r in res["per_problem"].items():
        em = r["edits_mean"]
        L.append(f"| {p} | {f3(em[x]['sheet_feas'], 2)} | {f3(em[ref]['sheet_feas'], 2)} | "
                 f"{f3(em[x]['rot_feas'], 2)} | {f3(em[ref]['rot_feas'], 2)} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

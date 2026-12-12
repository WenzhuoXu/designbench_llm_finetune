"""(Copy of rl9beval/seed3/readout_seed3.py, 12-12: family cells with no problems are left out; with a T4-only
problem file the T1-T3 cells were empty and line 152 failed on None - None. Nothing else changed.)
Three-seed restatement against the cs3 reference (coordinator 12-09 01:45, orders 1 and 2). CPU only, stored episodes.

  --ep ARM:SEED=GLOB   repeatable; --ref ARM names the reference (cs3, seeds 0-2); --drop PID is shown separately and
                       left out of the 'w/o PID' cells; --problems F ... (the measurement's files); --out PREFIX.

Per episode, everything readout D computes (readout_d.episode: dopt.score.trajectory q per call against the problem
files' own objective, i.e. the record scale, T4 log; S_B = .7 mean(q_1..q_B) + .3 q_B; first feasible call; refused,
malformed+unfinished, charged no-design calls; bounds (i), (ii), both on the stored q curve), plus meas_table.py's
per-decision quantities (thinking tokens per decision = mean of episode means; forced close = mean of episode shares;
refused per decision = refused decisions / decisions, pooled).

Definitions used in the tables:
  arm value of a problem      = mean over the arm's seeds of S_B on that problem.
  d vs ref three-seed mean    = per problem (arm value - ref three-seed mean), averaged over the cell; se over problems.
  ref seed sd                 = sd over the ref's seeds of the ref's cell mean S_B (se_seeds = sd / sqrt(seeds)).
  d vs ref seed k             = arm value (cell mean) - ref seed k (cell mean).
  seed-by-seed (arm with the ref's seeds): d_k = arm seed k - ref seed k; mean of d_k; se_seeds = sd(d_k) / sqrt(k);
                                se_problems = sd over problems of mean_k(arm_k - ref_k) / sqrt(n).
  readout-D split (a)/(b)     = readout_d.split_ab per problem for each (arm seed, ref seed) pair: seed by seed when the
                                arm has the ref's seeds, else the arm's seed against every ref seed; mean over pairs.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import OrderedDict

from readout_d import FAMS, TEACH_FFC, episode, ms, split_ab


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def sd(x):
    x = [v for v in x if v is not None]
    if len(x) < 2:
        return None
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def se_of(x):
    s = sd(x)
    return None if s is None else s / math.sqrt(len([v for v in x if v is not None]))


def per_decision(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    h = recs[0]
    ds = [r for r in recs if r.get("type") == "decision"]
    think, forced, refused = [], 0, 0
    for d in ds:
        rep = d.get("reply") or {}
        if "think_tokens" in rep:
            think.append(rep["think_tokens"])
            forced += bool(rep.get("forced_close"))
        refused += d["outcome"]["kind"] == "refused"
    n = max(1, len(ds))
    foot = recs[-1] if recs[-1].get("type") == "footer" else None
    return {"seed_hdr": h.get("seed"), "method": h.get("method"), "decisions": len(ds),
            "think_mean": sum(think) / len(think) if think else None, "forced_rate": forced / n if think else None,
            "refused_dec": refused, "failed": bool(foot is None or foot.get("failed"))}


def f3(x, n=3, sign=False):
    if x is None:
        return "–"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", action="append", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--drop", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = {}
    for fn in a.problems:
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                prob[p["problem_id"]] = p
    E, globs, nfiles, bad = OrderedDict(), {}, {}, []
    for spec in a.ep:
        key, pat = spec.split("=", 1)
        arm, seed = key.rsplit(":", 1)
        seed = int(seed)
        E.setdefault(arm, OrderedDict())[seed] = {}
        globs[f"{arm}:{seed}"] = pat
        files = sorted(glob.glob(pat))
        nfiles[f"{arm}:{seed}"] = len(files)
        for fn in files:
            pid = os.path.basename(fn).split("__")[0]
            if pid not in prob:
                continue
            pdc = per_decision(fn)
            if pdc["failed"] or int(pdc["seed_hdr"]) != seed:
                bad.append({"file": fn, "failed": pdc["failed"], "seed_hdr": pdc["seed_hdr"]})
                continue
            e = episode(fn, prob[pid])
            e.update(pdc)
            E[arm][seed][pid] = e
    ref = a.ref
    arms = [ref] + [x for x in E if x != ref]
    RS = list(E[ref])
    P = sorted(set.intersection(*[set(E[x][s]) for x in arms for s in E[x]]))
    fam = {p: p[:2] for p in P}
    cells = [("all", P)] + [(f, ss) for f in FAMS for ss in [[p for p in P if fam[p] == f]] if ss]
    if a.drop and a.drop in P:
        cells += [(f"all w/o {a.drop}", [p for p in P if p != a.drop]),
                  (f"{fam[a.drop]} w/o {a.drop}", [p for p in P if fam[p] == fam[a.drop] and p != a.drop])]

    def cm(x, s, ss, k="S_B"):
        return mean([E[x][s][p][k] for p in ss])

    def pv(x, p, k="S_B"):
        return mean([E[x][s][p][k] for s in E[x]])

    res = {"ref": ref, "arms": arms, "seeds": {x: list(E[x]) for x in arms}, "n_files": nfiles, "globs": globs,
           "excluded_files": bad, "n_problems": len(P), "drop": a.drop, "cells": [c for c, _ in cells],
           "B": sorted({E[x][s][p]["B"] for x in arms for s in E[x] for p in P})}

    # A. S_B per seed; seed means with se over seeds and over problems
    A = {}
    for x in arms:
        A[x] = {}
        for c, ss in cells:
            per = {s: cm(x, s, ss) for s in E[x]}
            pp = [pv(x, p) for p in ss]
            A[x][c] = {"per_seed": per, "mean": mean(pp), "se_seeds": se_of(list(per.values())),
                       "sd_seeds": sd(list(per.values())), "se_problems": ms(pp)[1], "n": len(ss)}
    res["S_B"] = A

    # B. differences to the reference
    D = {}
    for x in arms[1:]:
        D[x] = {}
        common = [s for s in E[x] if s in E[ref]]
        for c, ss in cells:
            d = [pv(x, p) - pv(ref, p) for p in ss]
            m, se, n = ms(d)
            r = {"n": n, "arm": mean([pv(x, p) for p in ss]), "ref": mean([pv(ref, p) for p in ss]), "d": m,
                 "se_problems": se, "W": sum(1 for v in d if v > 1e-12), "L": sum(1 for v in d if v < -1e-12),
                 "ref_sd_seeds": A[ref][c]["sd_seeds"], "ref_se_seeds": A[ref][c]["se_seeds"],
                 "d_vs_ref_seed": {s: mean([pv(x, p) for p in ss]) - cm(ref, s, ss) for s in RS}}
            dk = {s: cm(x, s, ss) - cm(ref, s, ss) for s in common}
            r["seed_by_seed"] = {"seeds": common, "d_k": dk, "mean": mean(list(dk.values())),
                                 "se_seeds": se_of(list(dk.values())),
                                 "se_problems": ms([mean([E[x][s][p]["S_B"] - E[ref][s][p]["S_B"] for s in common])
                                                    for p in ss])[1] if common else None}
            D[x][c] = r
    res["vs_ref"] = D

    # C. the dropped problem
    if a.drop and a.drop in P:
        res["drop_row"] = {x: {s: {"S_B": E[x][s][a.drop]["S_B"], "ffc": E[x][s][a.drop]["ffc"]} for s in E[x]}
                           for x in arms}

    # D. readout-D bounds on the reference, per seed and over seeds
    BD = {}
    for c, ss in cells:
        r = {"n": len(ss), "per_seed": {}}
        for s in RS:
            e = [E[ref][s][p] for p in ss]
            r["per_seed"][s] = {"S_B": mean([v["S_B"] for v in e]),
                                **{"gain_" + k[2:]: ms([v[k] - v["S_B"] for v in e]) for k in ("S_i", "S_ii", "S_both")},
                                "n_moved_ii": sum(1 for v in e if v["ffc"] is not None and v["ffc"] > TEACH_FFC[v["fam"]]),
                                "n_never": sum(1 for v in e if v["ffc"] is None),
                                "n_with_nodesign": sum(1 for v in e if v["nodesign_charged"] > 0)}
        for k in ("S_i", "S_ii", "S_both"):
            g = "gain_" + k[2:]
            pp = [mean([E[ref][s][p][k] - E[ref][s][p]["S_B"] for s in RS]) for p in ss]
            r[g] = {"mean": mean(pp), "se_problems": ms(pp)[1],
                    "se_seeds": se_of([r["per_seed"][s][g][0] for s in RS])}
        BD[c] = r
    res["bounds_ref"] = BD

    # E. feasibility timing, refusals, never feasible; per-decision quantities
    F = {}
    for x in arms:
        F[x] = {}
        for c, ss in cells[:5]:
            row = {}
            for s in list(E[x]) + ["pooled"]:
                sl = list(E[x]) if s == "pooled" else [s]
                es = [E[x][k][p] for k in sl for p in ss]
                f = [float(v["ffc"]) for v in es if v["ffc"] is not None]
                dec = sum(v["decisions"] for v in es)
                row[s] = {"episodes": len(es), "ffc": ms(f), "ffc_at0": sum(1 for v in f if v == 0),
                          "never": sum(1 for v in es if v["ffc"] is None),
                          "refused_ep": mean([v["refused"] for v in es]),
                          "invalid_ep": mean([v["invalid"] for v in es]),
                          "nodesign_ep": mean([v["nodesign_charged"] for v in es]),
                          "infeas_share": mean([v["infeas_share"] for v in es]),
                          "think_dec": mean([v["think_mean"] for v in es]),
                          "forced_close": mean([v["forced_rate"] for v in es]),
                          "refused_dec": sum(v["refused_dec"] for v in es) / max(1, dec)}
            F[x][c] = row
    res["timing"] = F

    # F. readout-D split (a)/(b) against the reference
    SP = {}
    for x in arms[1:]:
        xs = list(E[x])
        pairs = [(k, k) for k in RS] if all(k in E[x] for k in RS) else [(s, r) for s in xs for r in RS]
        SP[x] = {"pairs": pairs, "cells": {}}
        for c, ss in cells:
            per_pair = {}
            for s, r in pairs:
                ab = [split_ab(E[x][s][p], E[ref][r][p]) for p in ss]
                per_pair[f"{s}v{r}"] = {"d": ms([u[0] + u[1] for u in ab]), "a": ms([u[0] for u in ab]),
                                       "b": ms([u[1] for u in ab]), "one_never": sum(1 for u in ab if u[2] > 40)}
            pa = [mean([split_ab(E[x][s][p], E[ref][r][p])[0] for s, r in pairs]) for p in ss]
            pb = [mean([split_ab(E[x][s][p], E[ref][r][p])[1] for s, r in pairs]) for p in ss]
            SP[x]["cells"][c] = {"per_pair": per_pair,
                                 "a": {"mean": mean(pa), "se_problems": ms(pa)[1],
                                       "se_pairs": se_of([v["a"][0] for v in per_pair.values()])},
                                 "b": {"mean": mean(pb), "se_problems": ms(pb)[1],
                                       "se_pairs": se_of([v["b"][0] for v in per_pair.values()])},
                                 "d": {"mean": mean([u + v for u, v in zip(pa, pb)]),
                                       "se_problems": ms([u + v for u, v in zip(pa, pb)])[1]}}
    res["split"] = SP

    res["per_problem"] = {p: {x: {"S_B": {s: E[x][s][p]["S_B"] for s in E[x]}, "ffc": {s: E[x][s][p]["ffc"] for s in E[x]},
                                  "refused": {s: E[x][s][p]["refused"] for s in E[x]}, "mean": pv(x, p),
                                  "sd": sd([E[x][s][p]["S_B"] for s in E[x]])} for x in arms} for p in P}
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, a.out + ".md")
    print(json.dumps({"problems": len(P), "excluded": len(bad), "files": nfiles,
                      "S_B_all": {x: round(A[x]["all"]["mean"], 4) for x in arms}}))


def write_md(res, path):
    ref, arms, cells = res["ref"], res["arms"], res["cells"]
    main5 = cells[:5]
    L = [f"# Three-seed restatement against {ref} (seeds {res['seeds'][ref]})", "",
         f"{res['n_problems']} paired problems; B {res['B']}; files per arm:seed {json.dumps(res['n_files'])}; "
         f"excluded (failed or seed mismatch) {len(res['excluded_files'])}.", "",
         "Record scale (T4 log, others linear). se_problems = sd over problems / sqrt(n); se_seeds = sd over seeds / "
         "sqrt(seeds). Definitions in the script docstring.", "", "## 1. S_B per seed", "",
         "| arm | seed | " + " | ".join(cells) + " |", "|---" * (len(cells) + 2) + "|"]
    for x in arms:
        for s in res["seeds"][x]:
            L.append(f"| {x} | {s} | " + " | ".join(f3(res['S_B'][x][c]['per_seed'][s]) for c in cells) + " |")
        if len(res["seeds"][x]) > 1:
            L.append(f"| {x} | mean (se_seeds; se_problems) | " + " | ".join(
                f"{f3(res['S_B'][x][c]['mean'])} ({f3(res['S_B'][x][c]['se_seeds'])}; {f3(res['S_B'][x][c]['se_problems'])})"
                for c in cells) + " |")
    for x in arms[1:]:
        L += ["", f"## 2. {x} against {ref}", "",
              f"| cell (n) | {x} | {ref} three-seed mean | d vs three-seed mean (se_problems) W/L | {ref} seed sd (se_seeds) | "
              + " | ".join(f"d vs {ref} s{s}" for s in res["seeds"][ref]) + " | seed by seed: d_k | mean d_k (se_seeds; se_problems) |",
              "|---" * (7 + len(res["seeds"][ref])) + "|"]
        for c in cells:
            r = res["vs_ref"][x][c]
            sb = r["seed_by_seed"]
            dk = ", ".join(f"s{s} {f3(v, sign=True)}" for s, v in sb["d_k"].items())
            L.append(f"| {c} ({r['n']}) | {f3(r['arm'])} | {f3(r['ref'])} | {f3(r['d'], sign=True)} ({f3(r['se_problems'])}) "
                     f"{r['W']}/{r['L']} | {f3(r['ref_sd_seeds'])} ({f3(r['ref_se_seeds'])}) | "
                     + " | ".join(f3(r["d_vs_ref_seed"][s], sign=True) for s in res["seeds"][ref])
                     + f" | {dk} | {f3(sb['mean'], sign=True)} ({f3(sb['se_seeds'])}; {f3(sb['se_problems'])}) |")
    if res.get("drop_row"):
        L += ["", f"## 3. {res['drop']} (S_B, first feasible call; None = never feasible)", "",
              "| arm | " + " | ".join(f"seed {s}" for s in res["seeds"][ref]) + " |", "|---" * (1 + len(res["seeds"][ref])) + "|"]
        for x in arms:
            row = res["drop_row"][x]
            L.append(f"| {x} | " + " | ".join(
                (f"{f3(row[s]['S_B'])}, {row[s]['ffc']}" if s in row else "–") for s in res["seeds"][ref]) + " |")
    L += ["", f"## 4. readout-D bounds on {ref}: gain over its own S_B (se over problems)", "",
          "| cell (n) | seed | S_B | (i) no-design calls removed | (ii) first feasible at teacher train mean | both | moved by (ii) | "
          "never feasible | episodes with a no-design call |", "|---" * 9 + "|"]
    for c in cells:
        r = res["bounds_ref"][c]
        for s in res["seeds"][ref]:
            q = r["per_seed"][s]
            L.append(f"| {c} ({r['n']}) | {s} | {f3(q['S_B'])} | " + " | ".join(
                f"{f3(q[g][0], sign=True)} ({f3(q[g][1])})" for g in ("gain_i", "gain_ii", "gain_both"))
                     + f" | {q['n_moved_ii']} | {q['n_never']} | {q['n_with_nodesign']} |")
        L.append(f"| {c} ({r['n']}) | mean (se_problems; se_seeds) | {f3(res['S_B'][ref][c]['mean'])} | " + " | ".join(
            f"{f3(r[g]['mean'], sign=True)} ({f3(r[g]['se_problems'])}; {f3(r[g]['se_seeds'])})"
            for g in ("gain_i", "gain_ii", "gain_both")) + " | | | |")
    L += ["", "## 5. feasibility timing, refusals, never feasible; per-decision quantities", "",
          "first feasible call over feasible episodes (se; n; at call 0). Per decision: thinking tokens (mean of episode "
          "means), forced close (mean of episode shares), refused (pooled).", "",
          "| arm | seed | cell | episodes | first feasible call | never feasible | refused / ep | malformed+unfinished / ep | "
          "charged no-design / ep | infeasible-call share | think tok / dec | forced close / dec | refused / dec |",
          "|---" * 13 + "|"]
    for x in arms:
        for s in res["seeds"][x] + (["pooled"] if len(res["seeds"][x]) > 1 else []):
            for c in main5:
                q = res["timing"][x][c][s]
                fm, fs, fn = q["ffc"]
                L.append(f"| {x} | {s} | {c} | {q['episodes']} | {f3(fm, 2)} ({f3(fs, 2)}; {fn}; {q['ffc_at0']}) | {q['never']} | "
                         f"{f3(q['refused_ep'], 2)} | {f3(q['invalid_ep'], 2)} | {f3(q['nodesign_ep'], 2)} | "
                         f"{f3(q['infeas_share'])} | {f3(q['think_dec'], 0)} | {f3(q['forced_close'])} | {f3(q['refused_dec'])} |")
    for x in arms[1:]:
        sp = res["split"][x]
        L += ["", f"## 6. readout-D split of {x} - {ref}: (a) calls before both are feasible, (b) from then on plus the "
              f".3 final term; pairs {['s%dvs%d' % t for t in sp['pairs']]}", "",
              "| cell | pair | dS_B (se) | (a) (se) | (b) (se) | one never feasible |", "|---|---|---|---|---|---|"]
        for c in cells:
            r = sp["cells"][c]
            for k, v in r["per_pair"].items():
                L.append(f"| {c} | {k} | {f3(v['d'][0], sign=True)} ({f3(v['d'][1])}) | {f3(v['a'][0], sign=True)} "
                         f"({f3(v['a'][1])}) | {f3(v['b'][0], sign=True)} ({f3(v['b'][1])}) | {v['one_never']} |")
            L.append(f"| {c} | mean over pairs (se_problems; se_pairs) | {f3(r['d']['mean'], sign=True)} ({f3(r['d']['se_problems'])}) | "
                     f"{f3(r['a']['mean'], sign=True)} ({f3(r['a']['se_problems'])}; {f3(r['a']['se_pairs'])}) | "
                     f"{f3(r['b']['mean'], sign=True)} ({f3(r['b']['se_problems'])}; {f3(r['b']['se_pairs'])}) | |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

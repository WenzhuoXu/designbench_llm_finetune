"""Readout A (coordinator 12-08 16:35): where along the 40-call episode the teacher's S_B margin over cs3 arises, on
the 200 v4 train problems, seed 0 (the episodes behind FACTS.md line 145: .855 vs .791, -.064 se .010).

Episodes (existing files, no generation):
  teacher  Flash teacher_dsv41f seed 0 on the v4 train problems (gdrive trace/scratch/dopt/runs/harness/v4/teacher_T*/
           teacher_dsv41f/*__s0.jsonl; Orchard copy dopt_b1_9b/hzn2/teacher_v4)
  cs3      merged run3/final seed 0 on the same problems, the 12-06 train-pool episodes (pool_v1_9b/episodes/
           *__cs3_qwen35_9b_merged__s0.jsonl, pool sha1 7594cc72a09a)
Scale: dopt.score.trajectory q per call (0 while infeasible, .5 at the ordinary witness, 1 at the better witness),
witnesses and objective from the v4 train problem files; S_B = .7 mean(q_1..q_40) + .3 q_40. --t4-log sets T4's
q_scale to log; the run reports S_B under both T4 scales so the one that reproduces FACTS line 145 is named.
All per-problem paired (teacher - cs3), se = sd / sqrt(n) over problems; "all" = 200 problems (50 per family).

  PYTHONPATH=<harness> python episode_lead.py --teacher DIR --cs3 DIR --problems F ... --out PREFIX [--t4-log]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict

from dopt.replay import read_log
from dopt.score import s_at, trajectory

CS = (1, 2, 5, 10, 15, 20, 30, 40)
BANDS = ((1, 5), (6, 10), (11, 20), (21, 40))
FAMS = ("T1", "T2", "T3", "T4")
SMALL = 10


def episode(path, prob, t4_log):
    recs = read_log(path)[0]
    h = recs[0]
    p = dict(h["problem"])
    p["witnesses_private"] = prob["witnesses_private"]
    p["objective"] = dict(prob["objective"])
    if t4_log and h["problem_id"].startswith("T4"):
        p["objective"]["q_scale"] = "log"
    elif not t4_log:
        p["objective"].pop("q_scale", None)
    tr = trajectory([dict(h, problem=p)] + [r for r in recs[1:] if r.get("type") != "footer"])
    B = tr["B"]
    q, obj = tr["q"][:B + 1], tr["objective"][:B + 1]
    kinds = Counter(r["outcome"]["kind"] for r in recs if r.get("type") == "decision")
    uncharged = sum(1 for r in recs if r.get("type") == "decision" and not r["outcome"]["charged"])
    gq = [c for c in range(1, B + 1) if q[c] > q[c - 1] + 1e-12]
    go = [c for c in range(1, B + 1) if obj[c] is not None and obj[c] != obj[c - 1]]
    return {"pid": h["problem_id"], "B": B, "q": q, "S_B": s_at(q, B), "ffc": tr["first_feasible_call"],
            "infeas_share": sum(1 for c in range(1, B + 1) if q[c] <= 0) / B,
            "never": tr["first_feasible_call"] is None, "calls_used": tr["calls_used"],
            "gain_q_late_n": sum(1 for c in gq if c >= 21), "gain_q_late_sum": sum(q[c] - q[c - 1] for c in gq if c >= 21),
            "gain_obj_late_n": sum(1 for c in go if c >= 21),
            "no_gain_after10": not any(c > 10 for c in gq), "no_gain_after20": not any(c > 20 for c in gq),
            "refused": kinds["refused"], "invalid": kinds["malformed"] + kinds["unfinished"],
            "uncharged": uncharged, "decisions": sum(kinds.values()), "kinds": dict(kinds)}


def ms(x):
    n = len(x)
    if n == 0:
        return None, None, 0
    m = sum(x) / n
    se = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n) if n > 1 else None
    return m, se, n


def load(dirs, pattern):
    out = []
    for d in dirs:
        out += glob.glob(os.path.join(d, "**", pattern), recursive=True)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--cs3", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t4-log", action="store_true")
    a = ap.parse_args()
    prob = {}
    for fn in a.problems:
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                prob[p["problem_id"]] = p
    eps = {"T": {}, "C": {}}
    for arm, files in (("T", load([a.teacher], "*__s0.jsonl")),
                       ("C", load([a.cs3], "*__cs3_qwen35_9b_merged__s0.jsonl"))):
        for fn in files:
            pid = os.path.basename(fn).split("__")[0]
            if pid in prob:
                eps[arm][pid] = episode(fn, prob[pid], a.t4_log)
    pids = sorted(set(eps["T"]) & set(eps["C"]))
    cells = {"all": pids}
    for f in FAMS:
        cells[f] = [p for p in pids if p.startswith(f)]
    res = {"t4_log": a.t4_log, "n_teacher": len(eps["T"]), "n_cs3": len(eps["C"]), "n_paired": len(pids),
           "B": sorted({eps[x][p]["B"] for x in "TC" for p in pids}), "cells": {}}

    def paired(ss, fn):
        t = [fn(eps["T"][p]) for p in ss]
        c = [fn(eps["C"][p]) for p in ss]
        d = [x - y for x, y in zip(t, c)]
        md, sd, n = ms(d)
        return {"teacher": ms(t)[0], "cs3": ms(c)[0], "lead": md, "se": sd, "n": n,
                "W": sum(1 for x in d if x > 1e-12), "L": sum(1 for x in d if x < -1e-12)}

    for name, ss in cells.items():
        r = {"n": len(ss)}
        r["S_B"] = paired(ss, lambda e: e["S_B"])
        r["q_c"] = {c: paired(ss, lambda e, c=c: e["q"][c]) for c in CS}
        r["q_curve"] = {"teacher": [ms([eps["T"][p]["q"][c] for p in ss])[0] for c in range(1, 41)],
                        "cs3": [ms([eps["C"][p]["q"][c] for p in ss])[0] for c in range(1, 41)]}
        r["split"] = {f"{lo}-{hi}": paired(ss, lambda e, lo=lo, hi=hi: 0.7 * sum(e["q"][lo:hi + 1]) / e["B"])
                      for lo, hi in BANDS}
        r["split"]["final"] = paired(ss, lambda e: 0.3 * e["q"][e["B"]])
        r["feas"] = {k: paired(ss, fn) for k, fn in (
            ("infeas_share", lambda e: e["infeas_share"]),
            ("never_feasible", lambda e: float(e["never"])))}
        for arm in "TC":
            f = [eps[arm][p]["ffc"] for p in ss if eps[arm][p]["ffc"] is not None]
            r["feas"][f"ffc_{arm}"] = ms([float(x) for x in f])[:2] + (len(f),)
            r["feas"][f"ffc0_{arm}"] = sum(1 for x in f if x == 0)
        same = [p for p in ss if eps["T"][p]["ffc"] is not None and eps["C"][p]["ffc"] is not None
                and abs(eps["T"][p]["ffc"] - eps["C"][p]["ffc"]) <= 1]
        r["feas"]["same_start"] = paired(same, lambda e: e["S_B"])
        r["feas"]["same_start_feasible_at_0"] = sum(1 for p in same if eps["T"][p]["ffc"] == 0 and eps["C"][p]["ffc"] == 0)
        r["late"] = {k: paired(ss, fn) for k, fn in (
            ("gain_q_21_40_n", lambda e: e["gain_q_late_n"]), ("gain_q_21_40_sum", lambda e: e["gain_q_late_sum"]),
            ("gain_obj_21_40_n", lambda e: e["gain_obj_late_n"]),
            ("no_gain_after10", lambda e: float(e["no_gain_after10"])),
            ("no_gain_after20", lambda e: float(e["no_gain_after20"])))}
        r["decisions"] = {k: paired(ss, lambda e, k=k: e[k]) for k in ("refused", "invalid", "uncharged", "decisions")}
        kt, kc = Counter(), Counter()
        for p in ss:
            kt.update(eps["T"][p]["kinds"])
            kc.update(eps["C"][p]["kinds"])
        r["kinds_per_episode"] = {"teacher": {k: v / len(ss) for k, v in sorted(kt.items())},
                                  "cs3": {k: v / len(ss) for k, v in sorted(kc.items())}} if ss else {}
        res["cells"][name] = r
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, a.out + ".md")
    print(json.dumps({"t4_log": a.t4_log, "paired": len(pids), "B": res["B"],
                      "S_B": {k: [round(v["S_B"]["teacher"], 3), round(v["S_B"]["cs3"], 3), round(v["S_B"]["lead"], 3),
                                  round(v["S_B"]["se"], 3), v["S_B"]["W"], v["S_B"]["L"]] for k, v in res["cells"].items()}}))


def g(x, n=3, sign=True):
    if x is None:
        return "–"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def pr(d, n=3):
    t = "" if d["n"] >= SMALL else " TOO SMALL"
    return f"{g(d['lead'], n)} ({g(d['se'], n, False)}){t}"


def write_md(res, path):
    L = [f"# Teacher vs cs3 over whole episodes, 200 v4 train problems, seed 0 (T4 q_scale "
         f"{'log' if res['t4_log'] else 'linear'})", "",
         f"paired problems {res['n_paired']} (teacher {res['n_teacher']}, cs3 {res['n_cs3']}); B {res['B']}", ""]
    cells = list(res["cells"])
    L += ["## S_B", "", "| cell | n | teacher | cs3 | lead (se) | W/L |", "|---|---|---|---|---|---|"]
    for c in cells:
        s = res["cells"][c]["S_B"]
        L.append(f"| {c} | {s['n']} | {s['teacher']:.3f} | {s['cs3']:.3f} | {pr(s)} | {s['W']}/{s['L']} |")
    L += ["", "## 1. mean incumbent q_c: teacher / cs3 / lead (se)", "",
          "| cell | " + " | ".join(f"c={c}" for c in CS) + " |", "|---" * (len(CS) + 1) + "|"]
    for c in cells:
        r = res["cells"][c]["q_c"]
        L.append(f"| {c} | " + " | ".join(f"{r[k]['teacher']:.3f} / {r[k]['cs3']:.3f} / {pr(r[k])}" for k in CS) + " |")
    L += ["", "## 2. S_B margin split: .7 x mean-over-calls part by band, .3 x final", "",
          "| cell | 1-5 | 6-10 | 11-20 | 21-40 | final | total |", "|---|---|---|---|---|---|---|"]
    for c in cells:
        r = res["cells"][c]["split"]
        L.append(f"| {c} | " + " | ".join(pr(r[k]) for k in ("1-5", "6-10", "11-20", "21-40", "final"))
                 + f" | {pr(res['cells'][c]['S_B'])} |")
    L += ["", "## 3. feasibility", "",
          "| cell | infeasible-call share T / C (lead se) | never feasible T / C | first feasible call T / C "
          "(feasible eps; at 0) | margin, both feasible from the same call +-1 (n; both at 0) |", "|---|---|---|---|---|"]
    for c in cells:
        r = res["cells"][c]["feas"]
        i, nv, s = r["infeas_share"], r["never_feasible"], r["same_start"]
        L.append(f"| {c} | {i['teacher']:.3f} / {i['cs3']:.3f} ({pr(i)}) | {nv['teacher']:.3f} / {nv['cs3']:.3f} | "
                 f"{g(r['ffc_T'][0], 2, False)} / {g(r['ffc_C'][0], 2, False)} ({r['ffc_T'][2]} / {r['ffc_C'][2]}; "
                 f"{r['ffc0_T']} / {r['ffc0_C']}) | {pr(s)} ({s['n']}; {r['same_start_feasible_at_0']}) |")
    L += ["", "## 4. late behaviour (q gains as S_B sees them; objective changes for reference)", "",
          "| cell | q gains in 21-40, n T / C (lead se) | their total size T / C (lead se) | objective changes 21-40 T / C | "
          "no q gain after 10, T / C | no q gain after 20, T / C |", "|---|---|---|---|---|---|"]
    for c in cells:
        r = res["cells"][c]["late"]
        L.append(f"| {c} | {r['gain_q_21_40_n']['teacher']:.2f} / {r['gain_q_21_40_n']['cs3']:.2f} ({pr(r['gain_q_21_40_n'], 2)}) | "
                 f"{r['gain_q_21_40_sum']['teacher']:.4f} / {r['gain_q_21_40_sum']['cs3']:.4f} ({pr(r['gain_q_21_40_sum'], 4)}) | "
                 f"{r['gain_obj_21_40_n']['teacher']:.2f} / {r['gain_obj_21_40_n']['cs3']:.2f} | "
                 f"{r['no_gain_after10']['teacher']:.2f} / {r['no_gain_after10']['cs3']:.2f} | "
                 f"{r['no_gain_after20']['teacher']:.2f} / {r['no_gain_after20']['cs3']:.2f} |")
    L += ["", "## 5. decisions per episode: teacher / cs3 (lead se)", "",
          "| cell | refused | invalid (malformed + unfinished) | no counted call (revisit, stop) | all decisions |",
          "|---|---|---|---|---|"]
    for c in cells:
        r = res["cells"][c]["decisions"]
        L.append(f"| {c} | " + " | ".join(f"{r[k]['teacher']:.2f} / {r[k]['cs3']:.2f} ({pr(r[k], 2)})"
                                         for k in ("refused", "invalid", "uncharged", "decisions")) + " |")
    L += ["", "decision kinds per episode:", ""]
    for c in cells:
        k = res["cells"][c]["kinds_per_episode"]
        L.append(f"- {c}: teacher {json.dumps({x: round(v, 2) for x, v in k['teacher'].items()})}; "
                 f"cs3 {json.dumps({x: round(v, 2) for x, v in k['cs3'].items()})}")
    L += ["", "## q curve c = 1..40 (teacher, cs3), all", ""]
    qc = res["cells"]["all"]["q_curve"]
    L.append("teacher " + " ".join(f"{x:.3f}" for x in qc["teacher"]))
    L.append("cs3     " + " ".join(f"{x:.3f}" for x in qc["cs3"]))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

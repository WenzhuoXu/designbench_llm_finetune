"""Table of the 9B cold-start measurement (coordinator 12-03 addendum 2): SFT'd 9B vs base 9B on v4 heldout,
with the existing numbers of base Qwen3.8-27B and the Flash teacher where they exist on the same problems.

python meas_table.py --rescore RS.json --problems F [--problems F ...] --episodes DIR [--episodes DIR ...] \
    --arm METHOD=LABEL [--arm ...] --ref METHOD --out PREFIX

Per family and method, on the problem ids of the problems files (the measurement's files):
  S_20, S_B          dopt.rescore output (RS.json) at the family's scale of record (T4 log, others linear):
                     seeds within a problem, then problems; paired vs ref per problem (mean, se, W/T/L, n);
  feasible@B         share of episodes holding a feasible design at B;
  objective@B        raw final objective in the problem's units, median over feasible episodes; paired vs ref:
                     per problem the median over its feasible seeds, log ratio, sign set so > 0 = better than ref
                     (min: ln(ref / x), max: ln(x / ref)), mean (se, W/T/L, n) over problems feasible in both;
  thinking           tokens per decision (mean of episode means; student: reply.think_tokens, teacher: the executed
                     draw's think_qwen_tokens), forced-close rate (student: share of decisions closed by the budget);
  malformed          (malformed + unfinished) per decision; refused: refused per decision.
Episodes: footer present and not failed; one per (method, problem, seed).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

SCALE_OF_RECORD = {"T4": "log"}


def fam_of(f: str) -> str:
    return f.split("_")[0] if f.startswith("T") else f


def mse(xs):
    n = len(xs)
    if not n:
        return None, None
    m = sum(xs) / n
    return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else None)


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2)


def load_episode(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not recs or recs[-1].get("type") != "footer" or recs[-1].get("failed") or not recs[-1].get("score"):
        return None
    h, sc = recs[0], recs[-1]["score"]
    ds = [r for r in recs if r.get("type") == "decision"]
    kinds = defaultdict(int)
    think, forced, student, calls = [], 0, False, 0
    for d in ds:
        kinds[d["outcome"]["kind"]] += 1
        calls += int(d["outcome"].get("charged") or 0)
        rep = d.get("reply") or {}
        if "think_tokens" in rep:
            student = True
            think.append(rep["think_tokens"])
            forced += bool(rep.get("forced_close"))
        elif rep.get("draws") is not None and d.get("executed_draw") is not None:
            t = rep["draws"][d["executed_draw"]].get("think_qwen_tokens")
            if t is not None:
                think.append(t)
    n = max(1, len(ds))
    return {"method": h["method"], "problem_id": h["problem_id"], "seed": h.get("seed"), "family": fam_of(h["family"]),
            "feasible_B": bool(sc.get("feasible_B")), "objective_B": sc.get("objective_B"), "decisions": len(ds), "calls_used": calls,
            "malformed": kinds["malformed"] + kinds["unfinished"], "refused": kinds["refused"],
            "think_mean": sum(think) / len(think) if think else None,
            "forced_rate": forced / n if student else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--episodes", action="append", required=True)
    ap.add_argument("--arm", action="append", required=True, help="METHOD=LABEL (row order)")
    ap.add_argument("--ref", required=True, help="METHOD every other arm is paired against")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = {}
    for f in a.problems:
        for l in open(f, encoding="utf-8"):
            if l.strip():
                p = json.loads(l)
                prob[p["problem_id"]] = p
    arms = [s.split("=", 1) if "=" in s else (s, s) for s in a.arm]
    label = dict(arms)
    eps = {}
    for d in a.episodes:
        for path in sorted(glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True)):
            e = load_episode(path)
            if e and e["method"] in label and e["problem_id"] in prob:
                eps.setdefault((e["method"], e["problem_id"], e["seed"]), e)
    rs = json.load(open(a.rescore))
    S = {}                                   # (method, family) -> {S_B, S_20} at the scale of record
    for agg in rs["aggregate"]:
        for fam, v in (agg.get("families") or {}).items():
            if agg["scale"] == SCALE_OF_RECORD.get(fam, "linear"):
                S[(agg["method"], fam)] = v
    perS = defaultdict(dict)                 # (method, family) -> pid -> {S_B, S_20}
    for r in rs["per_problem"]:
        s = SCALE_OF_RECORD.get(r["family"], "linear")
        perS[(r["method"], r["family"])][r["problem_id"]] = {"S_B": r[f"S_B_{s}"], "S_20": r[f"S_20_{s}"]}
    fams = sorted({prob[p]["family"] for p in prob}, key=lambda f: fam_of(f))
    fams = sorted({fam_of(f) for f in fams})
    out = {"families": {}, "arms": arms, "ref": a.ref}
    f3 = lambda x: "-" if x is None else "%.3f" % x
    L = ["# 9B cold-start measurement: v4 heldout (v4.1 T1/T3, v4.1 T4 rev 2 log q, v4 T2), B 40, 3 seeds", "",
         "S at the scale of record (dopt.rescore). Paired = method - %s per problem: mean (se, W/T/L, n); objective "
         "paired as the log ratio of per-problem seed-median final objectives, > 0 = better than %s." % (
             label.get(a.ref, a.ref), label.get(a.ref, a.ref)), ""]
    for fam in fams:
        pids = sorted(p for p in prob if fam_of(prob[p]["family"]) == fam)
        direction = {p: prob[p]["objective"]["direction"] for p in pids}
        units = prob[pids[0]]["objective"].get("units", "") if pids else ""
        L += ["## %s (%d problems; objective %s, %s)" % (fam, len(pids), units, direction[pids[0]] if pids else "-"), "",
              "| method | problems / episodes | S_20 (se) | S_B (se) | dS_20 vs ref | dS_B vs ref | feasible@B | objective@B median | "
              "objective log gain vs ref | thinking tok / decision | forced close (think-budget hit) | malformed / decision | "
              "refused / decision | invalid / decision | calls used / episode |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        fam_out = {}
        ref_obj = {}
        by_m = {}
        for m, _ in arms:
            es = [e for (mm, p, _s), e in eps.items() if mm == m and p in direction]
            by_m[m] = es
            objs = defaultdict(list)
            for e in es:
                if e["feasible_B"] and e["objective_B"] is not None:
                    objs[e["problem_id"]].append(e["objective_B"])
            by_m[m] = (es, {p: median(v) for p, v in objs.items()})
        ref_obj = by_m.get(a.ref, ([], {}))[1]
        for m, lab in arms:
            es, pobj = by_m[m]
            if not es:
                L.append("| %s | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - |" % lab)
                continue
            dec = sum(e["decisions"] for e in es)
            th = [e["think_mean"] for e in es if e["think_mean"] is not None]
            fc = [e["forced_rate"] for e in es if e["forced_rate"] is not None]
            feas_objs = [e["objective_B"] for e in es if e["feasible_B"] and e["objective_B"] is not None]
            s = dict(S.get((m, fam), {}))
            for k in ("S_B", "S_20"):
                vals = [v[k] for v in perS.get((m, fam), {}).values() if v[k] is not None]
                s[k + "_se"] = mse(vals)[1]
            pair = {}
            if m != a.ref:
                for k in ("S_B", "S_20"):
                    ra, rb = perS.get((m, fam), {}), perS.get((a.ref, fam), {})
                    d = [ra[p][k] - rb[p][k] for p in ra if p in rb and ra[p][k] is not None and rb[p][k] is not None]
                    mm_, se = mse(d)
                    pair[k] = {"mean": mm_, "se": se, "n": len(d), "wtl": [sum(x > 1e-9 for x in d),
                               sum(abs(x) <= 1e-9 for x in d), sum(x < -1e-9 for x in d)]}
                lg = []
                for p, x in pobj.items():
                    r = ref_obj.get(p)
                    if r is not None and x > 0 and r > 0:
                        lg.append(math.log(r / x) if direction[p] == "min" else math.log(x / r))
                mm_, se = mse(lg)
                pair["log_gain"] = {"mean": mm_, "se": se, "n": len(lg), "wtl": [sum(x > 1e-9 for x in lg),
                                    sum(abs(x) <= 1e-9 for x in lg), sum(x < -1e-9 for x in lg)]}
            row = {"label": lab, "episodes": len(es), "problems": len({e["problem_id"] for e in es}),
                   "S_20": s.get("S_20"), "S_B": s.get("S_B"), "feasible_B": sum(e["feasible_B"] for e in es) / len(es),
                   "objective_B_median": median(feas_objs), "think_per_decision": sum(th) / len(th) if th else None,
                   "forced_close": sum(fc) / len(fc) if fc else None, "malformed_rate": sum(e["malformed"] for e in es) / max(1, dec),
                   "refused_rate": sum(e["refused"] for e in es) / max(1, dec),
                   "invalid_rate": sum(e["malformed"] + e["refused"] for e in es) / max(1, dec),
                   "calls_used": sum(e["calls_used"] for e in es) / len(es),
                   "S_20_se": s.get("S_20_se"), "S_B_se": s.get("S_B_se"), "paired_vs_ref": pair}
            fam_out[m] = row
            pf = lambda k: "-" if k not in pair or pair[k]["mean"] is None else "%+.3f (%s, %d/%d/%d, %d)" % (
                pair[k]["mean"], f3(pair[k]["se"]), *pair[k]["wtl"], pair[k]["n"])
            L.append("| %s | %d / %d | %s (%s) | %s (%s) | %s | %s | %.2f | %s | %s | %s | %s | %.3f | %.3f | %.3f | %.1f |" % (
                lab, row["problems"], len(es), f3(row["S_20"]), f3(row["S_20_se"]), f3(row["S_B"]), f3(row["S_B_se"]),
                pf("S_20"), pf("S_B"), row["feasible_B"],
                "-" if row["objective_B_median"] is None else "%.4g" % row["objective_B_median"], pf("log_gain"),
                "-" if row["think_per_decision"] is None else "%.0f" % row["think_per_decision"],
                "-" if row["forced_close"] is None else "%.3f" % row["forced_close"], row["malformed_rate"], row["refused_rate"],
                row["invalid_rate"], row["calls_used"]))
        out["families"][fam] = fam_out
        L.append("")
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

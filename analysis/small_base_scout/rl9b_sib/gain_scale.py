"""Part 3: what a larger per-call improvement is worth in S_B. cs3 seed-0 held-out episodes; the incumbent
trajectory is taken from dopt.score.trajectory with the measurement's problem files (scale of record: T1-T3
linear, T4 log). Every improving call (incumbent objective changes while an incumbent is already held) has its
gain multiplied by k, compounding along the episode:
  linear families:  o'_j = o'_{j-1} - k * (o_{j-1} - o_j)          (signed by direction)
  T4 (log scale):   o'_j = o'_{j-1} * (o_j / o_{j-1}) ** k           (the gain in log objective, the scale of record,
                    so a factor never drives the cost below zero)
First-feasibility calls and the supplied design keep their objective. q from dopt.score.q_of, which clips at the
`better` witness, so no further cap is needed for the score. S_B = 0.7 mean(q_1..q_B) + 0.3 q_B.

  PYTHONPATH=<repo_meas> python gain_scale.py --episodes GLOB --problems FILE ... --out PREFIX
"""
import argparse
import copy
import glob
import json
import math

from dopt.replay import read_log
from dopt.score import q_of, s_at, trajectory

FACTORS = (1.0, 1.25, 1.5, 2.0)


def scaled_q(tr, p, k, log_gain):
    obj = tr["objective"]
    d = p["objective"]["direction"]
    o2 = [obj[0]]
    for j in range(1, len(obj)):
        a, b = obj[j - 1], obj[j]
        if b is None:
            o2.append(None)
        elif a is None:
            o2.append(b)
        elif b == a:
            o2.append(o2[-1])
        elif log_gain and a > 0 and b > 0 and o2[-1] > 0:
            o2.append(o2[-1] * (b / a) ** k)
        else:
            o2.append(o2[-1] + k * (b - a))
    q = [q_of(o, True, p) if o is not None else 0.0 for o in o2]
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = {}
    for fn in a.problems:
        for l in open(fn, encoding="utf-8"):
            if l.strip():
                x = json.loads(l)
                prob[x["problem_id"]] = x
    rows = {}
    for path in sorted(glob.glob(a.episodes)):
        for recs in read_log(path):
            h, foot = recs[0], recs[-1]
            if foot.get("type") != "footer" or foot.get("failed") or h["problem_id"] in rows:
                continue
            pid = h["problem_id"]
            p = copy.deepcopy(h["problem"])
            src = prob[pid]
            p["witnesses_private"] = src["witnesses_private"]
            p["objective"] = dict(src["objective"])
            tr = trajectory([dict(h, problem=p)] + recs[1:])
            B = tr["B"]
            log_gain = p["objective"].get("q_scale", "linear") == "log"
            n_impr = sum(1 for j in range(1, B + 1) if tr["objective"][j - 1] is not None
                         and tr["objective"][j] != tr["objective"][j - 1])
            r = {"fam": pid.split("_")[0], "scale": p["objective"].get("q_scale", "linear"), "n_impr": n_impr,
                 "S": {}, "qB": {}}
            for k in FACTORS:
                q = scaled_q(tr, p, k, log_gain)
                r["S"][str(k)] = s_at(q, B)
                r["qB"][str(k)] = q[B]
            r["S_orig"] = s_at(tr["q"], B)
            rows[pid] = r
    fams = sorted({r["fam"] for r in rows.values()})
    res = {"n": len(rows), "per_family": {}, "total": {}, "problems": rows}

    def ms(x):
        m = sum(x) / len(x)
        sd = math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else 0.0
        return m, sd / math.sqrt(len(x))

    for f in fams:
        rs = [r for r in rows.values() if r["fam"] == f]
        d = {"n": len(rs), "S_B": ms([r["S"]["1.0"] for r in rs])[0],
             "check_vs_trajectory": max(abs(r["S"]["1.0"] - r["S_orig"]) for r in rs),
             "q_B_at_1": sum(1 for r in rs if r["qB"]["1.0"] >= 1.0 - 1e-12), "impr_calls": sum(r["n_impr"] for r in rs)}
        for k in FACTORS[1:]:
            m, s = ms([r["S"][str(k)] - r["S"]["1.0"] for r in rs])
            d[str(k)] = {"dS_B": m, "se": s, "q_B_at_1": sum(1 for r in rs if r["qB"][str(k)] >= 1.0 - 1e-12)}
        res["per_family"][f] = d
    for k in FACTORS[1:]:
        fm = [res["per_family"][f][str(k)]["dS_B"] for f in fams]
        allx = [r["S"][str(k)] - r["S"]["1.0"] for r in rows.values()]
        m, s = ms(allx)
        res["total"][str(k)] = {"dS_B_family_mean": sum(fm) / len(fm), "dS_B_40": m, "se_40": s}
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print(json.dumps({"n": res["n"], "per_family": res["per_family"], "total": res["total"]}, indent=1))


if __name__ == "__main__":
    main()

"""Readout D (coordinator 12-08 17:05): the S_B value of time-to-feasible and of calls that produced no design on the
40 held-out problems, and what the RL checkpoints did to them. CPU only, stored held-out episodes only.

Episodes (seed 0, B = 40, the 40 held-out problems of meas_r3; problem files sha256 as in every arm's LOG):
  --arm NAME=GLOB, repeatable; the first arm is the reference (cs3).
Scale: dopt.score.trajectory q per call with the problem files' own objective (record scale: T1-T3 linear, T4 log via
heldout_rev2's q_scale). S_B = .7 mean(q_1..q_B) + .3 q_B. "all" = 40 problems (10 per family). se = sd / sqrt(n)
over problems, paired by problem for every difference.

Bounds on the reference arm (item 4), computed by editing its stored q curve only:
  (i)  remove every charged call of kind refused, malformed or unfinished (they leave the incumbent unchanged, so
       q at such a call equals q at the call before); the remaining per-call q values move earlier in their order;
       the freed positions at the end take the episode's final q_B.
  (ii) let F be the first call with a feasible incumbent (trajectory's first_feasible_call) and T the teacher's
       train-mean first feasible call of the family (readout A: T1 6.43, T2 1.80, T3 2.78, T4 1.50; those means
       count episodes feasible at call 0 as 0). If F is None (never feasible), F = 0, or F <= T, the curve is left as
       it is. Otherwise, for an integer target t < F the curve becomes q'_1..q'_{t-1} = 0, q'_t.. = q_F, q_{F+1}, ..
       (shifted F - t calls earlier) with the last F - t positions taking q_B; S_B at a non-integer T is the linear
       interpolation between t = floor(T) and t = ceil(T) (a target t >= F is the unedited curve).
  both: (i) first, then (ii) on the edited curve with F recomputed on it.

  PYTHONPATH=<harness> python readout_d.py --arm cs3=GLOB --arm g40=GLOB ... --problems F ... --out PREFIX
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter

from dopt.replay import read_log
from dopt.score import s_at, trajectory

BANDS = ((1, 5), (6, 10), (11, 20), (21, 40))
FAMS = ("T1", "T2", "T3", "T4")
NODESIGN = ("refused", "malformed", "unfinished")
TEACH_FFC = {"T1": 6.43, "T2": 1.80, "T3": 2.78, "T4": 1.50}
SMALL = 10
EPS = 1e-9


def ms(x):
    x = [v for v in x if v is not None]
    n = len(x)
    if n == 0:
        return None, None, 0
    m = sum(x) / n
    se = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n) if n > 1 else None
    return m, se, n


def first_feas(q):
    return next((c for c in range(len(q)) if q[c] > 0), None)


def bound_i(q, ck, B):
    new = [q[0]] + [q[c] for c in range(1, B + 1) if c > len(ck) or ck[c - 1] not in NODESIGN]
    return new + [q[B]] * (B + 1 - len(new))


def bound_ii(q, B, T):
    F = first_feas(q)
    if F is None or F == 0 or F <= T:
        return s_at(q, B)

    def at(t):
        if t >= F:
            return s_at(q, B)
        new = [q[0]] + [0.0] * (t - 1) + q[F:B + 1]
        return s_at(new + [q[B]] * (B + 1 - len(new)), B)

    lo, hi = math.floor(T), math.ceil(T)
    if lo == hi:
        return at(lo)
    return (hi - T) * at(lo) + (T - lo) * at(hi)


def episode(path, prob):
    recs = read_log(path)[0]
    h = recs[0]
    p = dict(h["problem"])
    p["witnesses_private"] = prob["witnesses_private"]
    p["objective"] = dict(prob["objective"])
    tr = trajectory([dict(h, problem=p)] + [r for r in recs[1:] if r.get("type") != "footer"])
    B = tr["B"]
    q = tr["q"][:B + 1]
    dec = [r for r in recs if r.get("type") == "decision"]
    ck = [r["outcome"]["kind"] for r in dec if r["outcome"]["charged"]][:B]
    kinds = Counter(r["outcome"]["kind"] for r in dec)
    fam = h["problem_id"][:2]
    qi = bound_i(q, ck, B)
    q1 = next((c for c in range(B + 1) if q[c] >= 1 - EPS), None)
    e = {"pid": h["problem_id"], "fam": fam, "B": B, "q": q, "S_B": s_at(q, B), "ffc": tr["first_feasible_call"],
         "never": float(tr["first_feasible_call"] is None), "calls_used": tr["calls_used"],
         "infeas_share": sum(1 for c in range(1, B + 1) if q[c] <= 0) / B,
         "q1_share": sum(1 for c in range(1, B + 1) if q[c] >= 1 - EPS) / B, "q1_first": q1,
         "refused": kinds["refused"], "invalid": kinds["malformed"] + kinds["unfinished"],
         "uncharged": sum(1 for r in dec if not r["outcome"]["charged"]),
         "nodesign_charged": sum(1 for k in ck if k in NODESIGN),
         "S_i": s_at(qi, B), "S_ii": bound_ii(q, B, TEACH_FFC[fam]), "S_both": bound_ii(qi, B, TEACH_FFC[fam]),
         "ffc_after_i": first_feas(qi)}
    for lo, hi in BANDS:
        e[f"b{lo}-{hi}"] = 0.7 * sum(q[lo:hi + 1]) / B
    e["final"] = 0.3 * q[B]
    return e


def split_ab(r, c):
    """dS_B = (a) calls before both are feasible + (b) calls from then on; the .3 final term goes to (b) when both
    are feasible by B, else to (a)."""
    B = r["B"]
    Fb = max(r["ffc"], c["ffc"]) if r["ffc"] is not None and c["ffc"] is not None else B + 1
    d = [r["q"][k] - c["q"][k] for k in range(B + 1)]
    a = 0.7 * sum(d[1:min(Fb, B + 1)]) / B
    b = 0.7 * sum(d[max(Fb, 1):B + 1]) / B
    if Fb <= B:
        b += 0.3 * d[B]
    else:
        a += 0.3 * d[B]
    return a, b, Fb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = {}
    for fn in a.problems:
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                prob[p["problem_id"]] = p
    arms, eps, files = [], {}, {}
    for spec in a.arm:
        name, pat = spec.split("=", 1)
        arms.append(name)
        files[name] = sorted(glob.glob(pat))
        eps[name] = {}
        for fn in files[name]:
            pid = os.path.basename(fn).split("__")[0]
            if pid in prob:
                eps[name][pid] = episode(fn, prob[pid])
    ref = arms[0]
    pids = sorted(set.intersection(*[set(eps[x]) for x in arms]))
    cells = {"all": pids, **{f: [p for p in pids if p.startswith(f)] for f in FAMS}}
    res = {"arms": arms, "ref": ref, "n_files": {x: len(files[x]) for x in arms},
           "n_episodes": {x: len(eps[x]) for x in arms}, "n_paired": len(pids),
           "B": sorted({eps[x][p]["B"] for x in arms for p in pids}), "per_arm": {}, "vs_ref": {}, "bounds": {},
           "globs": {s.split("=", 1)[0]: s.split("=", 1)[1] for s in a.arm}}

    def mean_of(x, ss, k):
        return ms([eps[x][p][k] for p in ss])

    def paired(x, ss, fn):
        d = [fn(eps[x][p]) - fn(eps[ref][p]) for p in ss]
        m, se, n = ms(d)
        return {"arm": ms([fn(eps[x][p]) for p in ss])[0], "ref": ms([fn(eps[ref][p]) for p in ss])[0],
                "d": m, "se": se, "n": n, "W": sum(1 for v in d if v > 1e-12), "L": sum(1 for v in d if v < -1e-12)}

    for x in arms:
        res["per_arm"][x] = {}
        for cn, ss in cells.items():
            r = {"n": len(ss)}
            for k in ("S_B", "infeas_share", "never", "refused", "invalid", "uncharged", "q1_share",
                      "nodesign_charged", "calls_used") + tuple(f"b{lo}-{hi}" for lo, hi in BANDS) + ("final",):
                r[k] = mean_of(x, ss, k)
            f = [eps[x][p]["ffc"] for p in ss if eps[x][p]["ffc"] is not None]
            r["ffc"] = ms([float(v) for v in f])
            r["ffc_at0"] = sum(1 for v in f if v == 0)
            g = [eps[x][p]["q1_first"] for p in ss if eps[x][p]["q1_first"] is not None]
            r["q1_first"] = ms([float(v) for v in g])
            r["q1_first_median"] = sorted(g)[len(g) // 2] if g else None
            r["q1_first_at0"] = sum(1 for v in g if v == 0)
            res["per_arm"][x][cn] = r
        if x == ref:
            continue
        res["vs_ref"][x] = {}
        for cn, ss in cells.items():
            r = {"n": len(ss), "S_B": paired(x, ss, lambda e: e["S_B"])}
            r["bands"] = {f"{lo}-{hi}": paired(x, ss, lambda e, k=f"b{lo}-{hi}": e[k]) for lo, hi in BANDS}
            r["bands"]["final"] = paired(x, ss, lambda e: e["final"])
            ab = [split_ab(eps[x][p], eps[ref][p]) for p in ss]
            r["split_a"] = ms([v[0] for v in ab])
            r["split_b"] = ms([v[1] for v in ab])
            r["split_Fb0"] = sum(1 for v in ab if v[2] == 0)
            r["split_never"] = sum(1 for v in ab if v[2] > 40)
            r["split_Fb"] = ms([float(v[2]) for v in ab if v[2] <= 40])
            for k in ("refused", "invalid", "uncharged", "infeas_share", "never", "q1_share", "nodesign_charged"):
                r[k] = paired(x, ss, lambda e, k=k: e[k])
            r["ffc_both"] = paired(x, [p for p in ss if eps[x][p]["ffc"] is not None and eps[ref][p]["ffc"] is not None],
                                   lambda e: float(e["ffc"]))
            res["vs_ref"][x][cn] = r
    for cn, ss in cells.items():
        e = [eps[ref][p] for p in ss]
        base = ms([v["S_B"] for v in e])
        r = {"n": len(ss), "S_B": base}
        for k in ("S_i", "S_ii", "S_both"):
            r[k] = ms([v[k] for v in e])
            r["gain_" + k[2:]] = ms([v[k] - v["S_B"] for v in e])
        r["n_moved_ii"] = sum(1 for v in e if v["ffc"] is not None and v["ffc"] > TEACH_FFC[v["fam"]])
        r["n_never"] = sum(1 for v in e if v["ffc"] is None)
        r["n_with_nodesign"] = sum(1 for v in e if v["nodesign_charged"] > 0)
        res["bounds"][cn] = r
    res["per_problem"] = {p: {**{x: {k: eps[x][p][k] for k in ("S_B", "ffc", "infeas_share", "refused", "invalid",
                                                                 "nodesign_charged", "q1_share", "q1_first")}
                                 for x in arms},
                              "bounds_ref": {k: eps[ref][p][k] for k in ("S_i", "S_ii", "S_both")}}
                          for p in pids}
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, a.out + ".md")
    print(json.dumps({"paired": len(pids), "B": res["B"], "n_episodes": res["n_episodes"],
                      "S_B_all": {x: round(res["per_arm"][x]["all"]["S_B"][0], 4) for x in arms}}))


def f3(x, n=3, sign=False):
    if x is None:
        return "–"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def pm(t, n=3):
    m, se, k = t
    return f"{f3(m, n, True)} ({f3(se, n)})" + ("" if k >= SMALL else " TOO SMALL")


def pd(d, n=3, wl=False):
    s = f"{f3(d['d'], n, True)} ({f3(d['se'], n)})" + ("" if d["n"] >= SMALL else " TOO SMALL")
    return s + (f" {d['W']}/{d['L']}" if wl else "")


def write_md(res, path):
    arms, ref = res["arms"], res["ref"]
    cells = ["all"] + list(FAMS)
    L = ["# Readout D: feasibility timing and no-design calls on the 40 held-out problems, seed 0", "",
         f"paired problems {res['n_paired']}; B {res['B']}; episodes per arm {json.dumps(res['n_episodes'])}", "",
         "files:", ""] + [f"- {x}: `{res['globs'][x]}`" for x in arms]
    L += ["", "## S_B (record scale) per arm", "", "| arm | " + " | ".join(cells) + " |", "|---" * (len(cells) + 1) + "|"]
    for x in arms:
        L.append(f"| {x} | " + " | ".join(f3(res["per_arm"][x][c]["S_B"][0]) for c in cells) + " |")
    L += ["", "## 1. feasibility, decisions and q = 1 occupancy per arm (n problems per cell in brackets)", ""]
    hdr = ("| arm | cell (n) | infeasible-call share | first feasible call: mean (se; feasible eps n; at 0) | "
           "never feasible | refused / ep | malformed+unfinished / ep | uncharged / ep | charged no-design calls / ep | "
           "share of calls at q = 1 | first call at q = 1: mean (se; n reaching; median; at 0) |")
    L += [hdr, "|---" * 11 + "|"]
    for x in arms:
        for c in cells:
            r = res["per_arm"][x][c]
            fm, fs, fn = r["ffc"]
            qm, qs, qn = r["q1_first"]
            L.append(f"| {x} | {c} ({r['n']}) | {f3(r['infeas_share'][0])} | {f3(fm, 2)} ({f3(fs, 2)}; {fn}; {r['ffc_at0']}) | "
                     f"{f3(r['never'][0])} | {f3(r['refused'][0], 2)} | {f3(r['invalid'][0], 2)} | {f3(r['uncharged'][0], 2)} | "
                     f"{f3(r['nodesign_charged'][0], 2)} | {f3(r['q1_share'][0])} | "
                     f"{f3(qm, 2)} ({f3(qs, 2)}; {qn}; {r['q1_first_median']}; {r['q1_first_at0']}) |")
    L += ["", "## 2. S_B split per arm: .7 x mean-over-calls part by band, .3 x final", "",
          "| arm | cell | 1-5 | 6-10 | 11-20 | 21-40 | final | S_B |", "|---|---|---|---|---|---|---|---|"]
    for x in arms:
        for c in cells:
            r = res["per_arm"][x][c]
            L.append(f"| {x} | {c} | " + " | ".join(f3(r[k][0]) for k in ("b1-5", "b6-10", "b11-20", "b21-40", "final"))
                     + f" | {f3(r['S_B'][0])} |")
    L += ["", f"### paired difference from {ref} per band (se), n = problems", "",
          "| arm | cell (n) | 1-5 | 6-10 | 11-20 | 21-40 | final | dS_B (W/L) |", "|---|---|---|---|---|---|---|---|"]
    for x in arms[1:]:
        for c in cells:
            r = res["vs_ref"][x][c]
            L.append(f"| {x} | {c} ({r['n']}) | " + " | ".join(pd(r["bands"][k]) for k in ("1-5", "6-10", "11-20", "21-40", "final"))
                     + f" | {pd(r['S_B'], wl=True)} |")
    L += ["", f"## 3. dS_B vs {ref} split at the first call from which both are feasible (Fb = max of the two first "
          "feasible calls)", "",
          "(a) = calls 1..Fb-1 (feasibility timing), (b) = calls Fb..B plus the .3 final term; when either is never "
          "feasible, Fb = B + 1 and the whole difference, final term included, is (a). Paired per problem; se over problems.", "",
          "| arm | cell (n) | dS_B | (a) before both feasible | (b) after | Fb mean (se; n with Fb <= B) | both feasible at 0 | "
          "one never feasible | d refused / ep | d infeasible-call share | d malformed+unfinished / ep | d first feasible call (both feasible) |",
          "|---" * 12 + "|"]
    for x in arms[1:]:
        for c in cells:
            r = res["vs_ref"][x][c]
            fb = r["split_Fb"]
            L.append(f"| {x} | {c} ({r['n']}) | {pd(r['S_B'])} | {pm(r['split_a'])} | {pm(r['split_b'])} | "
                     f"{f3(fb[0], 2)} ({f3(fb[1], 2)}; {fb[2]}) | {r['split_Fb0']} | {r['split_never']} | "
                     f"{pd(r['refused'], 2)} | {pd(r['infeas_share'])} | {pd(r['invalid'], 2)} | {pd(r['ffc_both'], 2)} (n {r['ffc_both']['n']}) |")
    L += ["", f"## 4. bounds on {ref}, editing its stored q curves (rules in the script docstring)", "",
          "| cell (n) | S_B actual | (i) no-design calls removed: S_B, gain (se) | (ii) first feasible at teacher train mean: "
          "S_B, gain (se) | both: S_B, gain (se) | episodes moved by (ii) | never feasible (unchanged) | episodes with a "
          "no-design call |", "|---" * 8 + "|"]
    for c in cells:
        r = res["bounds"][c]
        L.append(f"| {c} ({r['n']}) | {f3(r['S_B'][0])} | {f3(r['S_i'][0])}, {pm(r['gain_i'])} | "
                 f"{f3(r['S_ii'][0])}, {pm(r['gain_ii'])} | {f3(r['S_both'][0])}, {pm(r['gain_both'])} | "
                 f"{r['n_moved_ii']} | {r['n_never']} | {r['n_with_nodesign']} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

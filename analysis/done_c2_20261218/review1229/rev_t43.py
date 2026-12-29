"""Review 12-29, Task 4.3: per-problem dissection of stored held-out episodes, CPU only.

Every line's cells are checked with cells.load (strict: a footer without `failed` for every (problem, seed); nothing is
written while one is missing). Per episode the numbers are readout_d.episode's (the record problem file's own
witnesses_private and objective; S_B = .7 mean(q_1..q_40) + .3 q_40; first feasible call = trajectory's
first_feasible_call) and readout_d.split_ab's (a) / (b) split for pairs, seed k with seed k. Added here: think budget
reached per decision (reply.forced_close), decision outcome kinds, and the action verbs of every executed call.

usage: PYTHONPATH=code/pair3k:code:$H python rev_t43.py --problems data/T4.jsonl --seeds 0-2 \
         --line NAME=DIR ... [--pair A:B ...] --out PREFIX        (writes PREFIX.json)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics as st
from collections import Counter

import cells as C
from readout_d import episode, split_ab

VERB = re.compile(r"([A-Z][A-Z0-9_]{2,})\s*\(")


def se(x):
    x = [v for v in x if v is not None]
    return st.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else None


def extras(path):
    from dopt.replay import read_log
    recs = read_log(path)[0]
    dec = [r for r in recs if r.get("type") == "decision"]
    kinds = Counter((r.get("outcome") or {}).get("kind") for r in dec)
    verbs = Counter()
    for r in dec:
        o = r.get("outcome") or {}
        if not o.get("charged"):
            continue
        txt = o.get("action_text") or ((r.get("parsed") or {}).get("action_text")) or ""
        vs = VERB.findall(txt)
        vs = [v for v in vs if v != "BUNDLE"]
        verbs.update(vs)
    fc = sum(1 for r in dec if (r.get("reply") or {}).get("forced_close"))
    tt = [(r.get("reply") or {}).get("think_tokens") for r in dec]
    tt = [t for t in tt if isinstance(t, (int, float))]
    return {"decisions": len(dec), "forced_close": fc, "kinds": dict(kinds), "verbs": dict(verbs),
            "think_tokens_median": st.median(tt) if tt else None,
            "stop_reason": recs[-1].get("stop_reason") if recs[-1].get("type") == "footer" else None}


def verbs_before(path, F):
    """Action verbs of charged calls before the first feasible call F (all charged calls when never feasible)."""
    from dopt.replay import read_log
    recs = read_log(path)[0]
    out = Counter()
    for r in recs:
        if r.get("type") != "decision":
            continue
        o = r.get("outcome") or {}
        if not o.get("charged"):
            continue
        if F is not None and (o.get("call") or 0) > F:
            break
        out.update(v for v in VERB.findall(o.get("action_text") or "") if v != "BUNDLE")
    return dict(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--line", action="append", required=True)
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    S = list(range(lo, hi + 1))
    prob = C.problems(a.problems)
    P = sorted(prob)
    lines = dict(x.split("=", 1) for x in a.line)
    loaded = {n: C.load(d, prob, S) for n, d in lines.items()}
    C.require({n: i for n, (_, i) in loaded.items()})
    E = {}
    for n, d in lines.items():
        E[n] = {}
        for p in P:
            for k in S:
                path = C.files_of(d, k)
                path = [f for f in path if f.rsplit("/", 1)[-1].rsplit("__s", 1)[0] == p][0]
                e = episode(path, prob[p])
                e.update(extras(path))
                e["verbs_before_feasible"] = verbs_before(path, e["ffc"])
                e["file"] = path
                e["feasB"] = e["q"][e["B"]] > 0
                del e["q"]
                E[n][(p, k)] = e
        # keep q for pairs
    Q = {n: {(p, k): episode(E[n][(p, k)]["file"], prob[p]) for p in P for k in S} for n in lines} if a.pair else {}
    res = {"problems": a.problems, "problems_sha256": C.sha256(a.problems), "seeds": S,
           "lines": {n: {"dir": lines[n], **{k: v for k, v in loaded[n][1].items() if k in ("files", "footers", "cells")},
                         "failed": len(loaded[n][1]["failed"])} for n in lines},
           "per_problem": {}, "line_summary": {}, "pairs": {}}
    for n in lines:
        rows = {}
        for p in P:
            es = [E[n][(p, k)] for k in S]
            fe = [e["ffc"] for e in es if e["ffc"] is not None]
            dec = sum(e["decisions"] for e in es)
            vb = Counter()
            for e in es:
                vb.update(e["verbs"])
            vbf = Counter()
            for e in es:
                vbf.update(e["verbs_before_feasible"])
            kd = Counter()
            for e in es:
                kd.update(e["kinds"])
            rows[p] = {"S40": st.mean(e["S_B"] for e in es), "per_seed_S40": [round(e["S_B"], 4) for e in es],
                       "feasible_at_B": sum(1 for e in es if e["feasB"]),
                       "ever_feasible": len(fe), "ffc_median": st.median(fe) if fe else None, "ffc_all": [e["ffc"] for e in es],
                       "decisions": dec, "think_budget_rate": sum(e["forced_close"] for e in es) / dec if dec else None,
                       "refused": sum(e["refused"] for e in es), "invalid": sum(e["invalid"] for e in es),
                       "kinds": dict(kd), "verbs": dict(vb), "verbs_before_feasible": dict(vbf),
                       "stop_reasons": dict(Counter(e["stop_reason"] for e in es)),
                       "think_tokens_median": st.median([e["think_tokens_median"] for e in es if e["think_tokens_median"] is not None] or [0])}
        res["per_problem"][n] = rows
        pm = [rows[p]["S40"] for p in P]
        sm = [st.mean(E[n][(p, k)]["S_B"] for p in P) for k in S]
        dec = sum(r["decisions"] for r in rows.values())
        fe = [E[n][(p, k)]["ffc"] for p in P for k in S if E[n][(p, k)]["ffc"] is not None]
        res["line_summary"][n] = {"S40": st.mean(pm), "se_problems": se(pm), "se_seeds": se(sm), "n": len(P) * len(S),
                                  "ever_feasible": len(fe), "feasible_at_B": sum(1 for e in E[n].values() if e["feasB"]), "ffc_median": st.median(fe) if fe else None,
                                  "think_budget_rate": sum(r["forced_close"] for r in E[n].values()) / dec if dec else None,
                                  "decisions": dec}
    for pr in a.pair:
        A, B = pr.split(":")
        per = {}
        for p in P:
            ab = [split_ab(Q[A][(p, k)], Q[B][(p, k)])[:2] for k in S]
            dd = [Q[A][(p, k)]["S_B"] - Q[B][(p, k)]["S_B"] for k in S]
            per[p] = {"d": st.mean(dd), "a": st.mean(x[0] for x in ab), "b": st.mean(x[1] for x in ab),
                      "d_per_seed": [round(x, 4) for x in dd]}
        out = {"per_problem": per}
        for key in ("d", "a", "b"):
            vals = [per[p][key] for p in P]
            if key == "d":
                seeds = [st.mean(Q[A][(p, k)]["S_B"] - Q[B][(p, k)]["S_B"] for p in P) for k in S]
            else:
                i = 0 if key == "a" else 1
                seeds = [st.mean(split_ab(Q[A][(p, k)], Q[B][(p, k)])[i] for p in P) for k in S]
            out[key] = {"mean": st.mean(vals), "se_problems": se(vals), "se_seeds": se(seeds)}
        out["W"] = sum(1 for p in P if per[p]["d"] > 0)
        out["L"] = sum(1 for p in P if per[p]["d"] < 0)
        res["pairs"][f"{A}-{B}"] = out
    json.dump(res, open(a.out + ".json", "w"), indent=1, default=str)
    print(json.dumps({n: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}
                      for n, s in res["line_summary"].items()}, indent=1))
    for k, v in res["pairs"].items():
        print(k, {x: {y: round(z, 4) for y, z in v[x].items() if z is not None} for x in ("d", "a", "b")}, v["W"], v["L"])


if __name__ == "__main__":
    main()

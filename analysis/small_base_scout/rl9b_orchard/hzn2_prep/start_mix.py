"""Readout D item 5: the start-phase mix used in run2 and run2k training, and estimator c's gradient weight per cell.
From the stored training rollouts and the training log only; nothing is rerun.

Start states: every update's batch is stored as <run>/rollouts_gpg/stepNNNNN/<group uid>__s<k>.jsonl (one uid per
start state, 128 per update). A start's phase is the pool's rule (dopt_rl/pool.py: "improve" if the prefix holds a
feasible incumbent, else "repair"), applied by replaying the stored file's own decisions 0..branch.at_decision-1 with
Episode.from_log(resolve=False) (no solver call). The family id is dopt.families.family_of(problem.family), the same
key as the trainer's cells.
Check against the log: for each update the replayed repair count n_r must be one of the counts consistent with the
logged dopt/signal_frac/repair, dopt/signal_frac/improve, dopt/groups and dopt/groups_with_signal.
Gradient weight: dopt/adv_share/<family>|<phase> as logged by dopt_rl/trainer.py (estimator c): the cell's share of
sum |advantage| over the update's rows.

  PYTHONPATH=<harness> python start_mix.py --run NAME=RUNDIR ... --ckpt NAME=RUN:FROM-TO[,RUN:FROM-TO] ... --out PREFIX
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

from dopt.episode import Episode
from dopt.families import family_of, make_env
from dopt.replay import read_log

CELLS = [f"T{i}|{p}" for p in ("repair", "improve") for i in range(1, 5)]
NUM = r"(-?[0-9.]+(?:e-?[0-9]+)?)"


def start_of(path):
    recs = read_log(path)[0]
    h = recs[0]
    t = (h.get("branch") or {}).get("at_decision")
    if t is None:
        return None
    p = h["problem"]
    ep, mism = Episode.from_log(recs, make_env(p["family"]), upto=int(t), resolve=False)
    return {"fam": family_of(p["family"]), "phase": "improve" if ep.incumbent() is not None else "repair",
            "mismatch": bool(mism), "calls": ep.calls, "at": int(t), "from": (h.get("branch") or {}).get("from_episode")}


def parse_log(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"step:(\d+) - dopt/", line)
        if not m:
            continue
        s = int(m.group(1))
        d = {}
        for k, v in re.findall(r"(dopt/[A-Za-z_]+(?:/[A-Za-z0-9_|]+)?):" + NUM, line):
            d[k] = float(v)
        out[s] = d                                   # last occurrence per step (a resumed run repeats lines)
    return out


def consistent_nr(d):
    G, S = d.get("dopt/groups"), d.get("dopt/groups_with_signal")
    fr, fi = d.get("dopt/signal_frac/repair"), d.get("dopt/signal_frac/improve")
    if None in (G, S, fr, fi):
        return None
    G, S = int(round(G)), int(round(S))
    ok = []
    for nr in range(G + 1):
        a, b = fr * nr, fi * (G - nr)
        if abs(a - round(a)) < 1e-6 and abs(b - round(b)) < 1e-6 and round(a) + round(b) == S:
            ok.append(nr)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = dict(s.split("=", 1) for s in a.run)
    steps = {}
    for name, rd in runs.items():
        logd = parse_log(os.path.join(rd, "logs", "train_gpg.log"))
        for sd in sorted(glob.glob(os.path.join(rd, "rollouts_gpg", "step*"))):
            s = int(os.path.basename(sd)[4:])
            uids = sorted({os.path.basename(f).split("__")[0] for f in glob.glob(os.path.join(sd, "*__s*.jsonl"))})
            cnt, miss, mism, calls = defaultdict(int), 0, 0, defaultdict(list)
            for u in uids:
                fs = sorted(glob.glob(os.path.join(sd, f"{u}__s*.jsonl")))
                st = start_of(fs[0])
                if st is None:
                    miss += 1
                    continue
                cell = f"{st['fam']}|{st['phase']}"
                cnt[cell] += 1
                mism += int(st["mismatch"])
                calls[cell].append(st["calls"])
            d = logd.get(s, {})
            nr = sum(v for k, v in cnt.items() if k.endswith("repair"))
            ok = consistent_nr(d)
            steps[(name, s)] = {"groups": len(uids), "no_branch": miss, "mismatch": mism, "count": dict(cnt),
                                "start_calls_mean": {k: sum(v) / len(v) for k, v in calls.items()},
                                "adv_share": {c: d.get(f"dopt/adv_share/{c}") for c in CELLS},
                                "logged_groups": d.get("dopt/groups"), "log_nr_candidates": ok,
                                "check": None if ok is None else (nr in ok), "in_log": bool(d)}
    res = {"runs": runs, "steps": {f"{k[0]}:{k[1]}": v for k, v in sorted(steps.items())}, "ckpt": {}}
    for spec in a.ckpt:
        name, parts = spec.split("=", 1)
        use = []
        for part in parts.split(","):
            rn, rg = part.split(":")
            lo, hi = map(int, rg.split("-"))
            use += [(rn, s) for s in range(lo, hi + 1)]
        have = [k for k in use if k in steps]
        r = {"updates_asked": len(use), "updates_found": len(have), "missing": [f"{k[0]}:{k[1]}" for k in use if k not in steps],
             "check_pass": sum(1 for k in have if steps[k]["check"]), "check_fail": [f"{k[0]}:{k[1]}" for k in have if steps[k]["check"] is False],
             "check_na": sum(1 for k in have if steps[k]["check"] is None), "cells": {}, "family": {}}
        for c in CELLS:
            sh = [steps[k]["count"].get(c, 0) / steps[k]["groups"] for k in have if steps[k]["groups"]]
            aw = [steps[k]["adv_share"][c] for k in have if steps[k]["adv_share"][c] is not None]
            r["cells"][c] = {"start_share": sum(sh) / len(sh) if sh else None, "start_min": min(sh) if sh else None,
                             "start_max": max(sh) if sh else None,
                             "adv_share": sum(aw) / len(aw) if aw else None, "adv_min": min(aw) if aw else None,
                             "adv_max": max(aw) if aw else None, "n_adv": len(aw)}
        for f in ("T1", "T2", "T3", "T4"):
            rr = [steps[k]["count"].get(f"{f}|repair", 0) for k in have]
            ii = [steps[k]["count"].get(f"{f}|improve", 0) for k in have]
            tot = [x + y for x, y in zip(rr, ii)]
            r["family"][f] = {"starts_per_update": sum(tot) / len(tot) if tot else None,
                              "repair_share_within_family": sum(rr) / sum(tot) if sum(tot) else None}
        rr = [sum(v for kk, v in steps[k]["count"].items() if kk.endswith("repair")) for k in have]
        r["repair_share_all"] = sum(rr) / sum(steps[k]["groups"] for k in have) if have else None
        r["adv_share_repair_all"] = (sum(sum(steps[k]["adv_share"][c] or 0 for c in CELLS if c.endswith("repair")) for k in have)
                                     / max(1, sum(1 for k in have if steps[k]["in_log"])))
        res["ckpt"][name] = r
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    L = ["# Start-phase mix and estimator-c gradient weight in run2 / run2k training", ""]
    for name, r in res["ckpt"].items():
        L += [f"## {name}: {r['updates_found']} of {r['updates_asked']} updates found (missing {r['missing']}); "
              f"log check passed {r['check_pass']}, failed {r['check_fail']}, not available {r['check_na']}", "",
              f"repair share of all starts {r['repair_share_all']:.3f}; repair cells' share of sum |advantage| "
              f"{r['adv_share_repair_all']:.3f}", "",
              "| cell | share of the 128 starts per update: mean (min-max) | share of sum abs advantage: mean (min-max; updates) |",
              "|---|---|---|"]
        for c, v in r["cells"].items():
            L.append(f"| {c} | {v['start_share']:.3f} ({v['start_min']:.3f}-{v['start_max']:.3f}) | "
                     + (f"{v['adv_share']:.3f} ({v['adv_min']:.3f}-{v['adv_max']:.3f}; {v['n_adv']})" if v["adv_share"] is not None else "–")
                     + " |")
        L += ["", "| family | starts per update | repair share within family |", "|---|---|---|"]
        for f, v in r["family"].items():
            L.append(f"| {f} | {v['starts_per_update']:.1f} | {v['repair_share_within_family']:.3f} |")
        L.append("")
    L += ["## per update", "", "| run:step | groups | " + " | ".join(CELLS) + " | adv share repair cells | check |",
          "|---" * (len(CELLS) + 4) + "|"]
    for k, v in res["steps"].items():
        ar = [v["adv_share"][c] for c in CELLS if c.endswith("repair") and v["adv_share"][c] is not None]
        L.append(f"| {k} | {v['groups']} | " + " | ".join(str(v["count"].get(c, 0)) for c in CELLS)
                 + f" | {sum(ar):.3f} | {v['check']} |" if ar else
                 f"| {k} | {v['groups']} | " + " | ".join(str(v["count"].get(c, 0)) for c in CELLS) + f" | – | {v['check']} |")
    with open(a.out + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(json.dumps({k: {"found": v["updates_found"], "check_pass": v["check_pass"], "fail": v["check_fail"],
                          "repair_share": v["repair_share_all"], "adv_repair": v["adv_share_repair_all"]}
                      for k, v in res["ckpt"].items()}))


if __name__ == "__main__":
    main()

"""pkb1: the draw quotas of one stage-6 run (data.dopt_quota_file), from the start rule's variant and shifts.

Scope: method and data only.

Specification: STAGE6_GEMINI.md 2.3 and 3 (PATH.md block "Stage 6 (pkb1), settled 12-17 00:30").
  repair      T1pub|repair 8, T3|repair 7, T4|repair 5
  variant A   T4|improve 24, T1pub|improve 12, T3|improve 8           (t4_lead)
  variant B   T1pub|improve 24, T4|improve 12, T3|improve 8           (t1_lead)
  shifts      4 starts each from the lead improve cell (A: T4|improve, B: T1pub|improve) to T1pub|repair, T3|improve
              (start rule: d_T1a < -se, d_T3 < -se). T2pub|improve 0 -> 4 (d_T2 < -se) needs the L_10 basin operator,
              which impl_pkb1 does not carry: such a shift is recorded under "not_applied" and the 4 starts stay.
  #post       per improve cell with n starts: T4 n_post = min(n // 2, max(round(n share_post), 4)), the rest split
              sheets / bare (odd start to sheets); T3 n_post = min(n // 2, max(round(n share_post), 2)), rest #feas;
              T1pub the same rule with 2 when the pool holds #post entries of T1pub, else all #feas.
              share_post = the pool's 'post' entries / improve entries of the stored episodes (source 'base') per
              family (pool_report.json "share_post", scripts/make_pool_pkb1.py).
  fixed / learner  half and half per draw key, the odd slot to fixed.
usage: python quotas_pkb1.py --report POOL/pool_report.json --variant A|B [--shift CELL ...] --out QUOTAS.json
"""
import argparse
import json
import sys

REPAIR = {"T1pub|repair": 8, "T3|repair": 7, "T4|repair": 5}
VARIANT = {"A": {"T4|improve": 24, "T1pub|improve": 12, "T3|improve": 8},
           "B": {"T1pub|improve": 24, "T4|improve": 12, "T3|improve": 8}}
LEAD = {"A": "T4|improve", "B": "T1pub|improve"}
SHIFTABLE = ("T1pub|repair", "T3|improve")
NOT_BUILT = ("T2pub|improve",)
POST_MIN = {"T4": 4, "T3": 2, "T1pub": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--variant", required=True, choices=("A", "B"))
    ap.add_argument("--shift", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = json.load(open(a.report, encoding="utf-8"))
    share = rep["share_post"]
    post_n = rep.get("post_entries", {})
    cells = dict(REPAIR)
    cells.update(VARIANT[a.variant])
    applied, not_applied = [], []
    for c in a.shift:
        if c in SHIFTABLE:
            cells[LEAD[a.variant]] -= 4
            cells[c] += 4
            applied.append(c)
        elif c in NOT_BUILT:
            not_applied.append(c)
        else:
            sys.exit(f"unknown shift {c}")
    counts = {}
    for c, n in cells.items():
        fam, phase = c.split("|")
        if phase == "repair" or n == 0:
            counts[c] = n
            continue
        has_post = fam != "T1pub" or int(post_n.get(fam, 0)) > 0
        n_post = min(n // 2, max(round(n * float(share.get(fam, 0.0))), POST_MIN[fam])) if has_post else 0
        rest = n - n_post
        if fam == "T4":
            counts[c + "#sheets"] = rest - rest // 2
            counts[c + "#bare"] = rest // 2
        else:
            counts[c + "#feas"] = rest
        if n_post:
            counts[c + "#post"] = n_post
    counts = {k: v for k, v in counts.items() if v > 0}
    assert sum(counts.values()) == 64, counts
    fl = {k: [v - v // 2, v // 2] for k, v in counts.items()}
    out = {"cell_counts": counts, "cell_fix_lrn": fl, "variant": a.variant, "cells": cells,
           "shifts_applied": applied, "not_applied": not_applied, "share_post": share, "report": a.report}
    with open(a.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    import os
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

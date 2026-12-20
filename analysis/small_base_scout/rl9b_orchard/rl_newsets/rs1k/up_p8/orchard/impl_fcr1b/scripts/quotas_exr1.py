"""exr1: the draw quotas of stage 8 (data.dopt_quota_file), STAGE8_GEMINI.md 2.4 and section 3 step 3.

Base table per variant (64 starts):
            T3|imp T3|rep T2pub|imp T1pub|imp T1pub|rep T4|imp T4|rep
  A t3_lead   16     7      14        8         6        8      5
  B t1_lead   12     7      12       12         8        8      5
  C t2_lead   10     7      20        8         6        8      5
then the step-3 shifts named in START_RULE.json ("shifts": [[cell, delta], ...], applied in order; every cell stays >= 4).
#post inside an improve cell with n starts: quotas_pkb1.py's rule, unchanged (T4 n_post = min(n // 2, max(round(n
share_post), 4)), the rest sheets / bare, odd start to sheets; T3 / T1pub / T2pub min(n // 2, max(round(n share_post), 2)),
the rest #feas; a family with no #post entry in the pool: all #feas). share_post / post_entries from pool_exr1's
pool_report.json. Fixed / learner (replay + archive + learner store) half and half per draw key, the odd slot to fixed.
usage: python quotas_exr1.py --report POOL/pool_report.json --rule START_RULE.json --out QUOTAS.json
"""
import argparse
import json
import os

BASE = {
    "A": {"T3|improve": 16, "T3|repair": 7, "T2pub|improve": 14, "T1pub|improve": 8, "T1pub|repair": 6,
          "T4|improve": 8, "T4|repair": 5},
    "B": {"T3|improve": 12, "T3|repair": 7, "T2pub|improve": 12, "T1pub|improve": 12, "T1pub|repair": 8,
          "T4|improve": 8, "T4|repair": 5},
    "C": {"T3|improve": 10, "T3|repair": 7, "T2pub|improve": 20, "T1pub|improve": 8, "T1pub|repair": 6,
          "T4|improve": 8, "T4|repair": 5},
}
POST_MIN = {"T4": 4, "T3": 2, "T1pub": 2, "T2pub": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--rule", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = json.load(open(a.report, encoding="utf-8"))
    rule = json.load(open(a.rule, encoding="utf-8"))
    var = str(rule["variant"])
    cells = dict(BASE[var])
    for c, dv in rule.get("shifts") or []:
        cells[c] += int(dv)
    assert sum(cells.values()) == 64 and min(cells.values()) >= 4, cells
    assert cells["T1pub|improve"] + cells["T1pub|repair"] <= 20, cells
    share, post_n = rep["share_post"], rep.get("post_entries", {})
    counts = {}
    for c, n in cells.items():
        fam, ph = c.split("|")
        if ph != "improve":
            counts[c] = n
            continue
        n_post = (min(n // 2, max(round(n * float(share.get(fam, 0.0))), POST_MIN[fam]))
                  if int(post_n.get(fam, 0)) > 0 else 0)
        rest = n - n_post
        if fam == "T4":
            counts[c + "#sheets"], counts[c + "#bare"] = rest - rest // 2, rest // 2
        else:
            counts[c + "#feas"] = rest
        if n_post:
            counts[c + "#post"] = n_post
    counts = {k: v for k, v in counts.items() if v > 0}
    assert sum(counts.values()) == 64, counts
    fl = {k: [v - v // 2, v // 2] for k, v in counts.items()}
    out = {"variant": var, "cells": cells, "cell_counts": counts, "cell_fix_lrn": fl, "share_post": share,
           "post_entries": post_n, "rule": a.rule, "report": a.report}
    with open(a.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

"""exr1: the confirmed draw of stage 8 (coordinator 12-19 06:45; STAGE8_VARIANT_GEMINI.md section 2), written as the
stage's quota file exr1/QUOTAS.json (data.dopt_quota_file). run_98n_exr1.sh uses an existing QUOTAS.json as it is, so
impl_exr1/scripts/quotas_exr1.py (variants A/B/C) is not run.
  cells   T3|improve 24, T3|repair 7, T2pub|improve 20, T4|improve 8, T4|repair 5; T1pub 0 (no T1pub cell, families kept)
  #post   quotas_pkb1.py's rule on pool_exr1's share_post: T4 min(n//2, max(round(n s), 4)), rest sheets / bare (odd to
          sheets); T3 / T2pub min(n//2, max(round(n s), 2)), rest #feas
  split   per cell, fixed / replay / archive as confirmed: T3|improve 12/6/6, T3|repair 4/2/1, T2pub|improve 10/5/5; T4 by
          stage 6, half and half per key (odd slot to fixed). pool.py gives the first ceil(lrn/2) learner slots of a key
          to replay, so in the tree improve cells the #post key takes an even learner count (2 x floor(n_post / 4))
          and the #feas key the rest of the cell's learner slots; the cell totals are the confirmed ones.
usage: python3 quotas_exr1v.py POOL/pool_report.json OUT.json
"""
import json
import os
import sys

CELLS = {"T3|improve": 24, "T3|repair": 7, "T2pub|improve": 20, "T4|improve": 8, "T4|repair": 5}
TREE_SPLIT = {"T3|improve": (12, 6, 6), "T3|repair": (4, 2, 1), "T2pub|improve": (10, 5, 5)}
POST_MIN = {"T4": 4, "T3": 2, "T2pub": 2}

rep_path, out_path = sys.argv[1], sys.argv[2]
rep = json.load(open(rep_path, encoding="utf-8"))
share, post_n = rep["share_post"], rep.get("post_entries", {})
counts, fl = {}, {}
for c, n in CELLS.items():
    fam, ph = c.split("|")
    if ph != "improve":
        counts[c] = n
        if c in TREE_SPLIT:
            f_, r_, a_ = TREE_SPLIT[c]
            assert f_ + r_ + a_ == n and r_ == (r_ + a_ + 1) // 2, (c, TREE_SPLIT[c])
            fl[c] = [f_, r_ + a_]
        else:
            fl[c] = [n - n // 2, n // 2]
        continue
    n_post = min(n // 2, max(round(n * float(share.get(fam, 0.0))), POST_MIN[fam])) if int(post_n.get(fam, 0)) > 0 else 0
    rest = n - n_post
    if fam == "T4":
        keys = {c + "#sheets": rest - rest // 2, c + "#bare": rest // 2, c + "#post": n_post}
        for k, v in keys.items():
            if v > 0:
                counts[k], fl[k] = v, [v - v // 2, v // 2]
        continue
    f_, r_, a_ = TREE_SPLIT[c]
    assert f_ + r_ + a_ == n, (c, TREE_SPLIT[c])
    lrn = r_ + a_
    lp = 2 * ((n_post // 2) // 2)          # the #post key's learner slots: even (exactly half replay), about half of it
    assert r_ == (lrn + 1) // 2 and lp <= lrn and n_post - lp <= f_, (c, n_post, TREE_SPLIT[c])
    assert (lrn - lp + 1) // 2 + lp // 2 == r_, (c, n_post, lp, TREE_SPLIT[c])
    counts[c + "#feas"], fl[c + "#feas"] = rest, [f_ - (n_post - lp), lrn - lp]
    if n_post:
        counts[c + "#post"], fl[c + "#post"] = n_post, [n_post - lp, lp]
assert sum(counts.values()) == 64, counts
assert all(sum(fl[k]) == counts[k] for k in counts), (counts, fl)
out = {"variant": "confirmed 12-19 06:45 (STAGE8_VARIANT_GEMINI.md 2)", "cells": dict(CELLS, **{"T1pub|improve": 0, "T1pub|repair": 0}),
       "cell_counts": counts, "cell_fix_lrn": fl, "tree_split_fixed_replay_archive": TREE_SPLIT, "share_post": share,
       "post_entries": post_n, "report": rep_path}
with open(out_path + ".tmp", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
os.replace(out_path + ".tmp", out_path)
print(json.dumps({"cell_counts": counts, "cell_fix_lrn": fl}))

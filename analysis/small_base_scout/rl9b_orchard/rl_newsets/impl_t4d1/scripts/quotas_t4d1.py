"""t4d1 start quotas per update: r2 section 1.4's formulas recomputed on the stage's pool (PLAN_t4disc_20261214.md A7).

Scope: method and data only.

  python quotas_t4d1.py --pool-report POOL/pool_report.json --rs1-logs 'RS1_RUN/logs/train_*.log' --k 2 --out QUOTAS.json

  starts      64 per update x 4 siblings (r2 1.3)
  n_rep       max(round(64 r_rep), ceil(12 / (4 p_contrast,rep)))
                r_rep           pool_report.json r_rep (repair share of the stored episodes' decision states)
                p_contrast,rep  rs1's T4|repair groups with a contrast / its T4|repair groups: the mean of
                                dopt/signal_frac/T4 over rs1's update lines (rs1 draws T4 from repair states only, so
                                the family's line is the cell's); 12 = SCALE_MIN_ROWS_BRANCH, 4 = siblings
  n_post      max(round((64 - n_rep) share_post), ceil(12 / (4 p_contrast,post)))
                share_post      pool_report.json share_post ('post' states / improve states of the stored episodes)
                p_contrast,post 1 - (1 - p)^4, p = share of cs3's infeasible class changes (class = sheet materials,
                                rotations, positions; 254 events) with a descendant raw-feasible design in a class
                                new since the edit within m <= k further charged calls: DESC[k] / 254
                                (stdeval_eval_20261210/T4D1_ITEMS_20261214.md item 1; coordinator's amendment of
                                12-14: the post class and its floor are at class level)
  sheets/bare the rest, half and half (r2 1.4 item 3: the held-out file's 5 / 5 split); an odd rest gives its last
              start to the class with more pool entries
  fixed / learner slots per key: half and half, the odd slot to the fixed entries (rs1's rule, dopt_fam_fix_lrn)
A key whose class has no pool entry gets no starts; its starts go to the other feasible-phase keys in the same order.
"""
import argparse
import glob
import json
import math
import re

STARTS, SIB, MIN_ROWS = 64, 4, 12
REGAIN = {1: 14, 2: 19, 3: 21, 4: 24}      # of 254 (T4D1_ITEMS_20261214.md item 1, descendant-only table, class level)
REGAIN_OF = 254


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-report", required=True)
    ap.add_argument("--rs1-logs", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.pool_report, encoding="utf-8") as f:
        rep = json.load(f)
    vals = []
    for path in sorted(glob.glob(a.rs1_logs)):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "step:" in line:
                    m = re.search(r"dopt/signal_frac/T4:\s*([-+0-9.eE]+)", line)
                    if m:
                        vals.append(float(m.group(1)))
    if not vals:
        raise SystemExit(f"ABORT: no dopt/signal_frac/T4 line in {a.rs1_logs} (p_contrast,rep is read from rs1's log)")
    p_rep = sum(vals) / len(vals)
    if p_rep <= 0.0:
        raise SystemExit("ABORT: rs1's T4|repair groups never produced a contrast; the floor of n_rep has no value")
    n_rep_share = round(STARTS * rep["r_rep"])
    n_rep_floor = math.ceil(MIN_ROWS / (SIB * p_rep))
    n_rep = max(n_rep_share, n_rep_floor)
    p = REGAIN[a.k] / REGAIN_OF
    p_post = 1.0 - (1.0 - p) ** SIB
    n_post_share = round((STARTS - n_rep) * rep["share_post"])
    n_post_floor = math.ceil(MIN_ROWS / (SIB * p_post))
    n_post = max(n_post_share, n_post_floor)
    tot = {k: v.get("total", 0) for k, v in rep["by_class"].items()}
    if not tot.get("post"):
        n_post = 0
    rest = STARTS - n_rep - n_post
    assert rest >= 0, (n_rep, n_post)
    big = "sheets" if tot.get("sheets", 0) >= tot.get("bare", 0) else "bare"
    n = {"sheets": rest // 2, "bare": rest // 2}
    n[big] += rest % 2
    for c in ("sheets", "bare"):
        if not tot.get(c):
            o = "bare" if c == "sheets" else "sheets"
            n[o], n[c] = n[o] + n[c], 0
    counts = {"T4|repair": n_rep, "T4|improve#post": n_post, "T4|improve#sheets": n["sheets"],
              "T4|improve#bare": n["bare"]}
    counts = {k: v for k, v in counts.items() if v > 0}
    assert sum(counts.values()) == STARTS, counts
    out = {"cell_counts": counts,
           "cell_fix_lrn": {k: [v - v // 2, v // 2] for k, v in counts.items()},
           "inputs": {"k": a.k, "r_rep": rep["r_rep"], "share_post": rep["share_post"], "p_contrast_rep": p_rep,
                      "rs1_update_lines": len(vals), "regain": [REGAIN[a.k], REGAIN_OF], "p_contrast_post": p_post,
                      "n_rep": {"share": n_rep_share, "floor": n_rep_floor},
                      "n_post": {"share": n_post_share, "floor": n_post_floor},
                      "pool_entries": tot, "pool_report": a.pool_report, "pool_sha1": rep.get("pool_sha1")}}
    with open(a.out + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    import os
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

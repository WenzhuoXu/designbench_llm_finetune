"""txr1: the draw quotas of stage 7 (data.dopt_quota_file), STAGE7_GEMINI.md 2.4.

  T1pub|improve 20: #post = min(10, max(round(20 share_post_T1pub), 2)), the rest #feas (share_post from pool_pkb1's
                    pool_report.json); T1pub|repair 12
  T4|improve 12: #sheets 4, #bare 4, #post 4;  T3|improve 8: #feas 6, #post 2;  T3|repair 7;  T4|repair 5
  fixed / learner half and half per draw key, the odd slot to fixed (learner slots of T1pub cells draw the archive
  first, pool.py _draw_arch).
usage: python quotas_txr1.py --report POOL/pool_report.json --out QUOTAS.json
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    share = json.load(open(a.report, encoding="utf-8"))["share_post"]
    n_post = min(10, max(round(20 * float(share.get("T1pub", 0.0))), 2))
    counts = {"T1pub|improve#feas": 20 - n_post, "T1pub|improve#post": n_post, "T1pub|repair": 12,
              "T4|improve#sheets": 4, "T4|improve#bare": 4, "T4|improve#post": 4,
              "T3|improve#feas": 6, "T3|improve#post": 2, "T3|repair": 7, "T4|repair": 5}
    assert sum(counts.values()) == 64, counts
    fl = {k: [v - v // 2, v // 2] for k, v in counts.items()}
    out = {"cell_counts": counts, "cell_fix_lrn": fl, "share_post": share, "report": a.report}
    with open(a.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

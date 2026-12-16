"""Path stage 4 (rs1k3, the rs1k repair RL second pass) start rule, the part read from stage 98d's and 98e's files
(coordinator 12-15 19:20).

Scope: method and data only.

  python start_rule_rs1k3.py --target TARGET_JSON --episodes T4=DIR:30 [--optional T1pub=DIR:12 T3=DIR:30 ...]
                             [--line 0.15]

t4d1p's stop checkpoint is the start unless
  (1) its reading on its own target is negative: T4 part (b) (calls after both episodes of a pair are feasible) of
      t4d1p - its actual start, stage S_40, point estimate below 0. TARGET_JSON is stage 98d's
      t4d1p_eval/tables/target_t4d1pg<N>_vs_<start>.json (t4d1_prep/start_rule_t4d1.py: "mean"); or
  (2) its held-out think-budget rate is above the line (.15) in a family measured: decisions whose reply ended at
      the think budget (reply.think_end == "budget") over all decisions of the family's stored episodes of t4d1p.
      --episodes families must be complete (98d's T4: a missing table or an incomplete T4 folder counts as stage 98d
      not having delivered: no checkpoint start). --optional families (stage 98e's) enter the rule when their folder
      holds the full set; otherwise they are listed as not measured.
Prints one JSON object (use_checkpoint, reason, the numbers); exit 0.
"""
import argparse
import glob
import json
import os


def think_rate(d):
    eps = n = b = 0
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        eps += 1
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("type") != "decision":
                    continue
                n += 1
                b += (r.get("reply") or {}).get("think_end") == "budget"
    return eps, n, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--optional", nargs="*", default=[])
    ap.add_argument("--line", type=float, default=0.15)
    a = ap.parse_args()
    out = {"target": a.target, "think_line": a.line, "think": {}, "not_measured": [], "b_mean": None}
    why = []
    try:
        t = json.load(open(a.target))
        out["b_mean"] = t.get("mean")
        out["b_se_problems"] = t.get("se_problems")
        out["b_se_seeds"] = t.get("se_seeds")
        out["pairs"] = t.get("pairs")
        out["ref"] = t.get("ref")
        if out["b_mean"] is None:
            why.append("stage 98d's table of t4d1p against its start has no T4 (b) mean")
        elif out["b_mean"] < 0.0:
            why.append("T4 (b) of t4d1p - %s is %+.4f, below 0" % (out["ref"], out["b_mean"]))
    except Exception as e:  # the table is not there or not readable
        why.append("stage 98d's table of t4d1p against its start is missing (%s: %s)" % (type(e).__name__, str(e)[:120]))
    for spec, required in [(s, True) for s in a.episodes] + [(s, False) for s in a.optional]:
        fam, rest = spec.split("=", 1)
        d, want = rest.rsplit(":", 1)
        eps, n, b = think_rate(d)
        rec = {"dir": d, "episodes": eps, "decisions": n, "budget": b, "rate": (b / n if n else None)}
        if eps != int(want) or n == 0:
            if required:
                out["think"][fam] = rec
                why.append("%s: %d of %s t4d1p held-out episodes in %s" % (fam, eps, want, d))
            else:
                out["not_measured"].append("%s (%d of %s episodes)" % (fam, eps, want))
            continue
        out["think"][fam] = rec
        if b / n > a.line:
            why.append("%s held-out think-budget rate %.3f (%d of %d decisions), above %.2f" % (fam, b / n, b, n, a.line))
    out["use_checkpoint"] = not why
    if why:
        out["reason"] = "; ".join(why)
    else:
        out["reason"] = "T4 (b) of t4d1p - %s is %+.4f (not below 0); held-out think-budget rate %s (none above %.2f)%s" % (
            out["ref"], out["b_mean"],
            ", ".join("%s %.3f" % (f, v["rate"]) for f, v in out["think"].items()), a.line,
            ("; not measured: " + ", ".join(out["not_measured"])) if out["not_measured"] else "")
    print(json.dumps(out))


if __name__ == "__main__":
    main()

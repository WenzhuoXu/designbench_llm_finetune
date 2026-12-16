"""Path stage 5 (imp1) start rule, the part read from stage 98g's files (coordinator 12-16 00:30).

Scope: method and data only.

  python start_rule_imp1.py --pair PAIR3_JSON --arm rs1k3 --ref-label START --episodes T1pub=DIR:12 T4=DIR:30 T3=DIR:30

rs1k3's stop checkpoint is the start unless
  (1) its reading on its own target is negative: part (a) (calls before both episodes of a pair are feasible) of the
      three-seed paired S_B table rs1k3 - its start on held-out T1pub, the table's mean over seeds
      (PAIR3_JSON: pairs[arm].cells.all.a.mean, written by lab27/step5/pair3_fam.py), point estimate below 0; or
  (2) its held-out think-budget rate is above the line (.15) in a family stage 98g measured: decisions whose reply
      ended at the think budget (reply.think_end == "budget") over all decisions of the family's stored episodes.
A missing table or an incomplete episode folder counts as stage 98g not having delivered: no checkpoint start.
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
    ap.add_argument("--pair", required=True)
    ap.add_argument("--arm", default="rs1k3")
    ap.add_argument("--ref-label", default="its start")
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--line", type=float, default=0.15)
    a = ap.parse_args()
    out = {"pair": a.pair, "think_line": a.line, "think": {}, "a_mean": None}
    why = []
    try:
        cell = json.load(open(a.pair))["pairs"][a.arm]["cells"]["all"]
        out["a_mean"] = cell["a"]["mean"]
        out["a_se_problems"] = cell["a"].get("se_problems")
        out["a_se_seeds"] = cell["a"].get("se_seeds")
        out["ref"] = json.load(open(a.pair)).get("ref")
        if out["a_mean"] is None:
            why.append("the T1pub table of %s against %s has no (a) mean" % (a.arm, a.ref_label))
        elif out["a_mean"] < 0.0:
            why.append("T1pub (a) of %s - %s is %+.4f, below 0" % (a.arm, a.ref_label, out["a_mean"]))
    except Exception as e:  # the table is not there or not readable
        why.append("stage 98g T1pub table of %s against %s is missing (%s: %s)" % (a.arm, a.ref_label, type(e).__name__, str(e)[:120]))
    for spec in a.episodes:
        fam, rest = spec.split("=", 1)
        d, want = rest.rsplit(":", 1)
        eps, n, b = think_rate(d)
        out["think"][fam] = {"dir": d, "episodes": eps, "decisions": n, "budget": b, "rate": (b / n if n else None)}
        if eps != int(want) or n == 0:
            why.append("%s: %d of %s %s held-out episodes in %s" % (fam, eps, want, a.arm, d))
        elif b / n > a.line:
            why.append("%s held-out think-budget rate %.3f (%d of %d decisions), above %.2f" % (fam, b / n, b, n, a.line))
    out["use_checkpoint"] = not why
    if why:
        out["reason"] = "; ".join(why)
    else:
        out["reason"] = "T1pub (a) of %s - %s is %+.4f (not below 0); held-out think-budget rate %s (none above %.2f)" % (
            a.arm, a.ref_label, out["a_mean"], ", ".join("%s %.3f" % (f, v["rate"]) for f, v in out["think"].items()), a.line)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

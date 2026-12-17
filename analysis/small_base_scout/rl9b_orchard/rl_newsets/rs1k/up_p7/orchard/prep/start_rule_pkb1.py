"""Path stage 6 (pkb1) start and variant rule, the part read from stage 98i's files (STAGE6_GEMINI.md section 3;
PATH.md "Stage 6 (pkb1), settled 12-17 00:30").

Scope: method and data only.

  python start_rule_pkb1.py --tables DIR --ref REF --t2-ref T2REF --arm imp1 \
      --episodes T1pub=DIR:12 T4=DIR:30 T3=DIR:30 T2pub=DIR:30 [--line 0.15]

Read from 98i's three-seed paired raw tables DIR/pair3_<arm>_vs_<REF>_<F>.json (pairs[arm].cells.all, mean over seeds,
se over problems):
  d_T1b, d_T1a   T1pub (b) and (a) against REF (imp1's actual start, rs1k3g26)
  d_T4, d_T3     T4 and T3 total S_40 against REF
  d_T2           T2pub total S_40 against T2REF (t4d1pg36, the stored T2pub episodes of stage 98e)
  think[f]       decisions whose reply ended at the think budget over all decisions of imp1's held-out episodes of f
Step 1: imp1's checkpoint is the start unless d_T1b < 0, max think > .15, or d_T4 < -2 se(T4); a missing table or an
  incomplete episode folder counts as stage 98i not having delivered. (Conditions (a) and (b) of the spec, the stop line
  of 98h_imp1d and the completion of 98i, are read by decide_start_pkb1.sh before this script runs.)
Step 2 (checkpoint start only): variant A (T4 lead) if d_T1b >= se(T1b) or d_T4 < -se(T4); else B (T1pub lead).
Step 3 (checkpoint start only): shifts of 4 starts from the lead improve cell: T1pub|repair if d_T1a < -se(T1a);
  T3|improve if d_T3 < -se(T3); T2pub|improve if d_T2 < -se(T2) (no L_10 operator is built: recorded in
  shifts_not_applied, never drawn).
Prints one JSON object; exit 0.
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


def cell(path, arm, part):
    c = json.load(open(path))["pairs"][arm]["cells"]["all"][part]
    if c.get("mean") is None or c.get("se_problems") is None:
        raise ValueError("%s: %s has no mean / se_problems" % (os.path.basename(path), part))
    return float(c["mean"]), float(c["se_problems"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--t2-ref", required=True)
    ap.add_argument("--arm", default="imp1")
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--line", type=float, default=0.15)
    a = ap.parse_args()
    out = {"tables": a.tables, "ref": a.ref, "t2_ref": a.t2_ref, "think_line": a.line, "think": {}, "d": {}}
    why = []
    spec = {"T1b": ("T1pub", a.ref, "b"), "T1a": ("T1pub", a.ref, "a"), "T4": ("T4", a.ref, "d"),
            "T3": ("T3", a.ref, "d"), "T2": ("T2pub", a.t2_ref, "d")}
    for k, (fam, ref, part) in spec.items():
        p = os.path.join(a.tables, "pair3_%s_vs_%s_%s.json" % (a.arm, ref, fam))
        try:
            m, se = cell(p, a.arm, part)
            out["d"][k] = {"mean": m, "se_problems": se, "table": p, "part": part}
        except Exception as e:  # the table is not there or not readable
            out["d"][k] = {"table": p, "part": part, "error": "%s: %s" % (type(e).__name__, str(e)[:160])}
            why.append("stage 98i table %s (%s) missing or unreadable" % (os.path.basename(p), part))
    for s in a.episodes:
        fam, rest = s.split("=", 1)
        d, want = rest.rsplit(":", 1)
        eps, n, b = think_rate(d)
        out["think"][fam] = {"dir": d, "episodes": eps, "decisions": n, "budget": b, "rate": (b / n if n else None)}
        if eps != int(want) or n == 0:
            why.append("%s: %d of %s held-out episodes of %s in %s" % (fam, eps, want, a.arm, d))
        elif b / n > a.line:
            why.append("%s held-out think-budget rate %.3f (%d of %d decisions), above %.2f" % (fam, b / n, b, n, a.line))
    D = out["d"]
    ok = lambda k: "mean" in D[k]
    if ok("T1b") and D["T1b"]["mean"] < 0.0:
        why.append("T1pub (b) of %s - %s is %+.4f, below 0" % (a.arm, a.ref, D["T1b"]["mean"]))
    if ok("T4") and D["T4"]["mean"] < -2.0 * D["T4"]["se_problems"]:
        why.append("T4 total of %s - %s is %+.4f, below -2 se (se %.4f)" % (a.arm, a.ref, D["T4"]["mean"], D["T4"]["se_problems"]))
    out["use_checkpoint"] = not why
    if why:
        out["reason"] = "; ".join(why)
        out["variant"], out["shifts"], out["shifts_not_applied"] = "B", [], []
    else:
        lead_a = D["T1b"]["mean"] >= D["T1b"]["se_problems"] or D["T4"]["mean"] < -D["T4"]["se_problems"]
        out["variant"] = "A" if lead_a else "B"
        sh, na = [], []
        if D["T1a"]["mean"] < -D["T1a"]["se_problems"]:
            sh.append("T1pub|repair")
        if D["T3"]["mean"] < -D["T3"]["se_problems"]:
            sh.append("T3|improve")
        if D["T2"]["mean"] < -D["T2"]["se_problems"]:
            na.append("T2pub|improve")
        out["shifts"], out["shifts_not_applied"] = sh, na
        out["reason"] = ("T1pub (b) %+.4f (se %.4f), T4 %+.4f (se %.4f), T1pub (a) %+.4f, T3 %+.4f, T2pub %+.4f vs %s; "
                         "think %s (none above %.2f)") % (
            D["T1b"]["mean"], D["T1b"]["se_problems"], D["T4"]["mean"], D["T4"]["se_problems"], D["T1a"]["mean"],
            D["T3"]["mean"], D["T2"]["mean"], a.t2_ref,
            ", ".join("%s %.3f" % (f, v["rate"]) for f, v in out["think"].items()), a.line)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

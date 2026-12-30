"""nc27.py: natural-close shares (reply.think_end != "budget") of one method's episodes (Task 10.11). Standard library only.

  python3 -I nc27.py EPDIR [EXPECTED_N]

Definitions are those of the cs5 collection's progress.py (review_20261229/build_cs5eps/progress.py, stats(), cache v2),
copied unchanged so the Job 4 number and the Piece 3 number mean the same thing:
  new incumbent  charged decisions of kind solve/divergence/archive whose call returned a feasible design with a strictly
                 better objective than the best feasible design held before it (supplied designs count)
  new leader     charged decisions whose call returned a design (not a divergence, no solver failure) that ranks strictly
                 before every design held before it under rank_key (feasible first by objective, else least total violation)
  all decisions  every decision with a reply
Only finished episodes count (EPDIR/*.jsonl ending in a footer not marked failed). Pooled over decisions; the
episode-mean share is printed alongside (episodes with no event of that kind are left out of that mean).
"""
import collections
import glob
import json
import os
import sys

NEW = ("solve", "divergence", "archive")


def one(path):
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    h, foot = recs[0], recs[-1]
    if foot.get("type") != "footer" or foot.get("failed"):
        return None
    mn = h["problem"]["objective"]["direction"] == "min"
    inc = None

    def better(res):
        return inc is None or (res["objective"] < inc["objective"] if mn else res["objective"] > inc["objective"])

    def rank(res):
        if res["feasible"] and res["objective"] is not None:
            return (0, res["objective"] if mn else -res["objective"])
        return (1, float(sum(max(0.0, -c["margin"]) for c in res["constraints"])))

    lead = None
    for r in recs:
        if r["type"] == "supplied":
            res = r["node"]["result"]
            if res["feasible"] and res["objective"] is not None and better(res):
                inc = res
            if not res.get("failure") and (lead is None or rank(res) < lead):
                lead = rank(res)
    c = collections.Counter()
    kinds = collections.Counter()
    for r in recs:
        if r["type"] != "decision":
            continue
        o = r["outcome"]
        kinds[o["kind"]] += 1
        rep = r.get("reply")
        nat = rep is not None and rep.get("think_end") != "budget"
        if rep is not None:
            c["all"] += 1
            c["all_nat"] += nat
            c["te_" + str(rep.get("think_end"))] += 1
        if not o["charged"]:
            continue
        c["calls"] += 1
        if o["kind"] in NEW and r.get("node"):
            res = r["node"]["result"]
            if o["kind"] != "divergence" and not res.get("failure"):
                if lead is None or rank(res) < lead:
                    lead = rank(res)
                    if rep is not None:
                        c["lead"] += 1
                        c["lead_nat"] += nat
            if res["feasible"] and res["objective"] is not None and better(res):
                inc = res
                if rep is not None:
                    c["inc"] += 1
                    c["inc_nat"] += nat
    return h, foot, c, kinds


def main():
    ed = sys.argv[1]
    exp = int(sys.argv[2]) if len(sys.argv) > 2 else None
    rows, skipped = [], []
    for p in sorted(glob.glob(os.path.join(ed, "*.jsonl"))):
        x = one(p)
        (rows if x else skipped).append(x or os.path.basename(p))
    methods = sorted({h["method"] for h, _, _, _ in rows})
    cells = {(h["problem_id"], h["seed"]) for h, _, _, _ in rows}
    print("episodes finished %d (cells %d, problems %d, seeds %s), method %s; not counted: %d %s" % (
        len(rows), len(cells), len({p for p, _ in cells}), sorted({s for _, s in cells}), ",".join(methods),
        len(skipped), skipped[:5]))
    if exp is not None and len(rows) != exp:
        print("NOTE: expected %d finished episodes" % exp)
    tot, kinds = collections.Counter(), collections.Counter()
    for _, _, c, k in rows:
        tot.update(c)
        kinds.update(k)
    print("decision kinds: %s; think_end: %s; counted calls %d" % (
        dict(sorted(kinds.items())), {k[3:]: v for k, v in sorted(tot.items()) if k.startswith("te_")}, tot["calls"]))
    print()
    print("| decisions | natural close / decisions | pooled share | episode-mean share (episodes) |")
    print("|---|---|---|---|")
    for lab, a, b in (("new incumbent", "inc_nat", "inc"), ("new leader", "lead_nat", "lead"), ("all decisions", "all_nat", "all")):
        per = [c[a] / c[b] for _, _, c, _ in rows if c[b]]
        print("| %s | %d/%d | %s | %s (%d) |" % (lab, tot[a], tot[b], "%.3f" % (tot[a] / tot[b]) if tot[b] else "n/a",
                                               "%.3f" % (sum(per) / len(per)) if per else "n/a", len(per)))


if __name__ == "__main__":
    main()

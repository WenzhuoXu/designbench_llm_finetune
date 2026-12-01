"""kshot1 guard (CPU): an adapter's answers vs the base's on the same phase-0 SIB prompts (arm D's settings).

    python kshot1_guard.py subset --sib-queries queries_sib.jsonl --n 30 --seed 0 --out guard_subset.tsv
    python kshot1_guard.py score --queries Q --adapter preds_adapter.jsonl --base preds_sib.jsonl --subset guard_subset.tsv

Counts per arm on the subset: think blocks closed (think_end 'closed'); answers in the asked form (facets reader:
VERDICT readable; an applied answer writes a direction word for every named metric, a refused one a REASON line);
answers whose think block or answer text holds 'CHECK RESULT' or 'SIMULATOR RESULTS' (the trained user-side format
leaking into the assistant turn). Guard (coordinator): the adapter clearly worse than the base (> 5 points) on any of
these = the user-side format is finished.
"""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.environ.get("CON1_LIB", os.path.dirname(os.path.abspath(__file__))))


def cmd_subset(a):
    rows = [json.loads(l) for l in open(a.sib_queries, encoding="utf-8")]
    pick = random.Random("kshot1-guard|%d" % a.seed).sample(rows, a.n)
    with open(a.out, "w") as fo:
        for r in sorted(pick, key=lambda r: r["sid"]):
            fo.write("%s\t0\n" % r["sid"])
    print("guard subset: %d questions %s -> %s" % (a.n, dict(collections.Counter(r["variant"] for r in pick)), a.out))


def cmd_score(a):
    import facets as F
    Q = {}
    for l in open(a.queries, encoding="utf-8"):
        q = json.loads(l)
        Q[q["sid"]] = q
    sub = [l.split("\t")[0] for l in open(a.subset) if l.strip()]

    def load(p):
        out = {}
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            out.setdefault(r["sid"], r)
        return out
    arms = {"adapter": load(a.adapter), "base": load(a.base)}
    res = {}
    for name, P in arms.items():
        c = collections.Counter()
        for qid in sub:
            r = P.get(qid)
            if r is None or str(r.get("finish", "")).startswith("error"):
                c["missing"] += 1
                continue
            sid, qi = qid.rsplit("|", 1)
            q = Q[sid]
            c["n"] += 1
            c["closed"] += r.get("think_end") == "closed"
            pf = F.pred_facets(r.get("text"), "dir", q)
            reg = pf["regime"]
            if reg.startswith("applied"):
                ok = all(k in (pf.get("dir") or {}) for k in q["metrics0"])
            elif reg == "unreadable":
                ok = False
            else:
                ok = "REASON" in (r.get("text") or "")
            c["form"] += ok
            blob = (r.get("think") or "") + "\n" + (r.get("text") or "")
            c["leak"] += ("CHECK RESULT" in blob) or ("SIMULATOR RESULTS" in blob)
            c["think_tokens"] += int(r.get("think_tokens") or 0)
        res[name] = c
        n = max(1, c["n"])
        print("%-8s n %2d (missing %d) | think closed %.3f | asked form %.3f | CHECK RESULT / SIMULATOR RESULTS in the turn %.3f"
              " | mean think tokens %.0f" % (name, c["n"], c["missing"], c["closed"] / n, c["form"] / n, c["leak"] / n,
                                             c["think_tokens"] / n))
    A, B = res["adapter"], res["base"]
    na, nb = max(1, A["n"]), max(1, B["n"])
    worse = []
    for k, lab in (("closed", "think closed"), ("form", "asked form")):
        d = A[k] / na - B[k] / nb
        if d < -0.05:
            worse.append("%s %+.3f" % (lab, d))
    d = A["leak"] / na - B["leak"] / nb
    if d > 0.05:
        worse.append("CHECK RESULT text +%.3f" % d)
    print("GUARD: %s" % ("FAIL (adapter worse by > 5 points: %s)" % "; ".join(worse) if worse else "PASS"))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("subset")
    s.add_argument("--sib-queries", required=True)
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    c = sp.add_parser("score")
    for x in ("queries", "adapter", "base", "subset"):
        c.add_argument("--" + x, required=True)
    a = ap.parse_args()
    (cmd_subset if a.cmd == "subset" else cmd_score)(a)


if __name__ == "__main__":
    main()

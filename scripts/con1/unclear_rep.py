"""Run-to-run stability of the word 'unclear' (CPU; 11-28, parent's order, arm D-unclear-rep): two D-unclear runs of
the same questions, per line.

    CON1_LIB=lib_v9 python unclear_rep.py --queries queries_v3_inv2cs.jsonl --qflags flags_v3_inv2cs.tsv \\
        --lflags line_flags_v3_inv2cs.tsv --run1 preds_dirunc_A.jsonl --run2 preds_dirunc_B.jsonl --armd D8K \\
        [--reader facets|indep] --out REPORT.txt

Lines: headline set (coupled metrics, no line flag) of truth-applied unflagged questions both runs answered, where
both runs write the line. Per family and pooled per group, on moving lines (true up/down) and on unchanged lines:
  both runs 'unclear' / exactly one / neither: share of lines, and arm D's accuracy on each group (moving lines)
  among lines both runs commit on: same word in both runs
Also per question: the share of answers whose set of unclear lines is identical in the two runs.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/storage/wxu/con1/full_eval")
import dir_split as DS  # noqa: E402

F = DS.F


def r_(x, a, b):
    return x[a] / x[b] if x[b] else float("nan")


def main():
    ap = argparse.ArgumentParser()
    for x in ("queries", "qflags", "lflags", "run1", "run2", "armd", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--reader", choices=("facets", "indep"), default="facets")
    a = ap.parse_args()
    qs = {}
    for l in open(a.queries, encoding="utf-8"):
        q = json.loads(l)
        qs[q["sid"]] = q
    qflag = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(a.qflags) if l.strip()}
    lflag = {(l.split("\t")[0], int(l.split("\t")[1]), l.split("\t")[2]) for l in open(a.lflags) if l.strip()}
    A, B, D = DS.load(a.run1), DS.load(a.run2), DS.load(a.armd)
    keys = sorted(k for k in A if k in B and k in D and k[0] in qs)
    C = collections.defaultdict(collections.Counter)
    for k in keys:
        q = qs[k[0]]
        m = q["moves"][k[1]]
        fam = q["variant"]
        va, _, da = DS.read(A[k].get("text"), "dirunc", q, a.reader)
        vb, _, db = DS.read(B[k].get("text"), "dirunc", q, a.reader)
        x = C[fam]
        x["questions"] += 1
        x["text identical"] += A[k].get("text") == B[k].get("text")
        x["verdict differs"] += va != vb
        if k in qflag or m["verdict"] == "refused" or va != "applied" or vb != "applied":
            continue
        ua = {kk for kk, v in da.items() if v == "unclear"}
        ub = {kk for kk, v in db.items() if v == "unclear"}
        x["applied in both"] += 1
        x["same unclear set"] += ua == ub
        vd, _, dd = DS.read(D[k].get("text"), "dir", q, a.reader)
        for met, b0 in q["metrics0"].items():
            av = m["metrics_after"].get(met)
            if not (isinstance(av, (int, float)) and isinstance(b0, (int, float))) or met in F.DIRECT.get(fam, set()) \
                    or (k[0], k[1], met) in lflag or met not in da or met not in db:
                continue
            td = DS.tdir(float(b0), float(av))
            kind = "moving" if td != "same" else "unchanged"
            n_unc = (da[met] == "unclear") + (db[met] == "unclear")
            grp = ("both", "one", "neither")[2 - n_unc]
            x["%s lines" % kind] += 1
            x["%s %s" % (kind, grp)] += 1
            if kind == "moving":
                x["moving %s D right" % grp] += vd == "applied" and dd.get(met) == td
            if grp == "neither":
                x["%s neither same word" % kind] += da[met] == db[met]
    out = []
    w = out.append
    w("# unclear_rep, reader %s; run 1 %s; run 2 %s; arm D %s; %d questions in both" % (
        a.reader, a.run1, a.run2, a.armd, len(keys)))
    fams = sorted(C)
    for g, glab in (("heldout_problem", "trained"), ("heldout_family", "unseen")):
        gf = [f for f in fams if any(qs[k[0]]["variant"] == f and qs[k[0]]["group"] == g for k in keys)]
        if not gf:
            continue
        rows = [(f, C[f]) for f in gf] + [("POOLED " + glab, sum((C[f] for f in gf), collections.Counter()))]
        w("\n## %s: per question" % glab)
        for f, x in rows:
            w("  %-18s questions %4d | answer text identical %.3f | verdict differs %d | applied in both %d: same set of "
              "unclear lines %.3f" % (f, x["questions"], r_(x, "text identical", "questions"), x["verdict differs"],
                                      x["applied in both"], r_(x, "same unclear set", "applied in both")))
        for kind in ("moving", "unchanged"):
            w("\n## %s, %s lines both runs write: unclear in both / one / neither%s; same word on lines neither marks" % (
                glab, kind, " (arm D's accuracy on each)" if kind == "moving" else ""))
            for f, x in rows:
                n = x["%s lines" % kind]
                parts = []
                for grp in ("both", "one", "neither"):
                    s = "%s %.3f" % (grp, r_(x, "%s %s" % (kind, grp), "%s lines" % kind))
                    if kind == "moving":
                        s += " (D %.3f, n %d)" % (r_(x, "moving %s D right" % grp, "moving %s" % grp), x["moving %s" % grp])
                    parts.append(s)
                w("  %-18s %5d lines | %s | same word %.3f" % (
                    f, n, " | ".join(parts), r_(x, "%s neither same word" % kind, "%s neither" % kind)))
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("UNCLEAR_REP_DONE")


if __name__ == "__main__":
    main()

"""Arm D-unclear table (CPU; con1-2m-rows, 11-28, parent's orders): can the base say in one run which directions it
cannot determine?

    CON1_LIB=lib_v9 python unclear_table.py --queries queries_v3_inv2cs.jsonl --qflags flags_v3_inv2cs.tsv \\
        --lflags line_flags_v3_inv2cs.tsv --comp comp_preds.pkl --comp-best comp_best.pkl --ref S1A,S1H \\
        --unclear preds_dirunc.jsonl --armd D8K [--armd-rep REP_ORCH --armd-rep REP_DRC] \\
        [--reader facets|indep] --out REPORT.txt

Questions: those answered by D-unclear, arm D (and the arm-D repeats when given) and stage 1; truth-applied, no
question flag.
Line sets: 'headline' = coupled metrics (not facets.DIRECT) without a line flag; then each line flag apart
(exogenous, subthreshold, categorical; DIRECT metrics included there). 'moving' = true up/down, 'unchanged' = true
same. D-unclear's word per line: up / down / same / unclear (its own class, read for the 'dirunc' form), or absent.
Tables (per family and pooled per group, for each line set):
  unclear share among the lines D-unclear writes, on moving and on unchanged lines (+ absent share)
  moving lines, committed (up/down/same written) vs unclear: D-unclear on committed lines; arm D, stage 1, TABLE on the
    committed lines and on the unclear lines; also restricted to the lines the TABLE gets wrong
  moving lines arm D got wrong / right: share marked unclear
  with the repeats: moving lines by the three arm-D runs (all right / all wrong / disagree): unclear share
  headline moving lines per family: the verb x metric cells with the most unclear lines and with the most committed
    wrong lines (top 8 each)
Defects block: think_end; answers without a VERDICT line at a line start; markdown tables; answers over 300 answer
tokens; answers cut at the answer cap; applied answers whose every line is 'unclear'.
"""
import argparse
import collections
import json
import os
import pickle
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/storage/wxu/con1/full_eval")
import dir_split as DS  # noqa: E402

F = DS.F
SETS = ("headline", "exogenous", "subthreshold", "categorical")


def r_(x, a, b):
    return x[a] / x[b] if x[b] else float("nan")


def main():
    ap = argparse.ArgumentParser()
    for x in ("queries", "qflags", "lflags", "comp", "comp_best", "ref", "unclear", "armd", "out"):
        ap.add_argument("--" + x.replace("_", "-"), required=True)
    ap.add_argument("--armd-rep", action="append", default=[])
    ap.add_argument("--reader", choices=("facets", "indep"), default="facets")
    a = ap.parse_args()
    qs = {}
    for l in open(a.queries, encoding="utf-8"):
        q = json.loads(l)
        qs[q["sid"]] = q
    qflag = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(a.qflags) if l.strip()}
    lflags = collections.defaultdict(set)
    for l in open(a.lflags):
        if l.strip():
            s_, j_, k_, f_ = l.rstrip("\n").split("\t")
            lflags[(s_, int(j_), k_)].add(f_)
    comp = pickle.load(open(a.comp, "rb"))
    best = pickle.load(open(a.comp_best, "rb"))
    U = DS.load(a.unclear)
    D = DS.load(a.armd)
    R = [DS.load(p) for p in a.armd_rep]
    S1 = {}
    for p in a.ref.split(","):
        S1.update(DS.load(p))
    keys = sorted(k for k in U if k in D and all(k in r for r in R) and k in S1 and k[0] in qs)
    out = []
    w = out.append
    w("# unclear_table, reader %s; D-unclear %s; arm D %s; repeats %s; %d questions" % (
        a.reader, a.unclear, a.armd, a.armd_rep or "none", len(keys)))
    fams = sorted({qs[k[0]]["variant"] for k in keys})
    # defects
    w("\n## defects (all %d questions)" % len(keys))
    w("  think_end D-unclear %s; arm D %s" % (dict(collections.Counter(str(U[k].get("think_end")) for k in keys)),
                                             dict(collections.Counter(str(D[k].get("think_end")) for k in keys))))
    c = collections.Counter()
    for k in keys:
        t = U[k].get("text") or ""
        c["no VERDICT line at a line start"] += not re.search(r"^\**VERDICT\**\s*:", t, re.M)
        c["markdown table"] += ("|--" in t or "| --" in t)
        c["answer tokens > 300"] += (U[k].get("answer_tokens") or 0) > 300
        c["cut at the answer cap"] += U[k].get("finish") == "length"
        v, _, d = DS.read(t, "dirunc", qs[k[0]], a.reader)
        if v == "applied":
            c["applied answers"] += 1
            c["applied answers with every written line 'unclear'"] += bool(d) and all(x == "unclear" for x in d.values())
            c["applied answers with at least one 'unclear'"] += any(x == "unclear" for x in d.values())
    w("  %s" % dict(c))
    # lines
    C = collections.defaultdict(collections.Counter)          # (line set, family)
    cells = collections.defaultdict(collections.Counter)      # (family, verb, metric), headline moving lines
    for k in keys:
        q = qs[k[0]]
        m = q["moves"][k[1]]
        if k in qflag or m["verdict"] == "refused":
            continue
        fam = q["variant"]
        verb = DS.DL.verb_of(m)
        vu, _, du = DS.read(U[k].get("text"), "dirunc", q, a.reader)
        rd = [DS.read(x[k].get("text"), "dir", q, a.reader) for x in [D] + R]
        vs, _, ds = DS.read(S1[k].get("text"), S1[k].get("target", "facetm"), q, a.reader)
        for met, b0 in q["metrics0"].items():
            av = m["metrics_after"].get(met)
            if not (isinstance(av, (int, float)) and isinstance(b0, (int, float))):
                continue
            fl = lflags.get((k[0], k[1], met), set())
            sets = sorted(fl) if fl else (["headline"] if met not in F.DIRECT.get(fam, set()) else [])
            if not sets:
                continue
            td = DS.tdir(float(b0), float(av))
            wu = du.get(met) if vu == "applied" and met in du else None
            dok = [r[0] == "applied" and r[2].get(met) == td for r in rd]
            sok = vs == "applied" and ds.get(met) == td
            tok = comp.get((k, met), {}).get(best.get(fam)) == td
            for lset in sets:
                x = C[(lset, fam)]
                kind = "moving" if td != "same" else "unchanged"
                x[kind + " lines"] += 1
                if wu is None:
                    x[kind + " absent"] += 1
                    continue
                x[kind + " written"] += 1
                x[kind + " unclear"] += wu == "unclear"
                if td == "same":
                    continue
                for part in ("all", "tablewrong"):
                    if part == "tablewrong" and tok:
                        continue
                    side = "unc" if wu == "unclear" else "com"
                    x["%s %s n" % (part, side)] += 1
                    x["%s %s U" % (part, side)] += wu == td
                    x["%s %s D" % (part, side)] += dok[0]
                    x["%s %s S1" % (part, side)] += sok
                    x["%s %s TAB" % (part, side)] += tok
                x["D %s n" % ("right" if dok[0] else "wrong")] += 1
                x["D %s unclear" % ("right" if dok[0] else "wrong")] += wu == "unclear"
                if R:
                    grp = "3 right" if all(dok) else "3 wrong" if not any(dok) else "disagree"
                    x["runs %s n" % grp] += 1
                    x["runs %s unclear" % grp] += wu == "unclear"
            if "headline" in sets and td != "same" and wu is not None:
                cc = cells[(fam, verb, met)]
                cc["n"] += 1
                cc["unclear"] += wu == "unclear"
                cc["committed"] += wu != "unclear"
                cc["committed wrong"] += wu not in ("unclear", td)
                cc["D right on unclear"] += wu == "unclear" and dok[0]
    for g, glab in (("heldout_problem", "trained"), ("heldout_family", "unseen")):
        gf = [f for f in fams if any(qs[k[0]]["variant"] == f and qs[k[0]]["group"] == g for k in keys)]
        if not gf:
            continue
        for lset in SETS:
            rows = [(f, C[(lset, f)]) for f in gf if C[(lset, f)]["moving lines"] + C[(lset, f)]["unchanged lines"]]
            if not rows:
                continue
            rows.append(("POOLED " + glab, sum((x for _, x in rows), collections.Counter())))
            w("\n## %s, line set '%s': unclear share among written lines (moving | unchanged); absent share; share of "
              "arm D's wrong / right moving lines marked unclear" % (glab, lset))
            for f, x in rows:
                w("  %-18s moving %5d: unclear %.3f absent %.3f | unchanged %5d: unclear %.3f absent %.3f | arm D wrong "
                  "%5d: unclear %.3f | arm D right %5d: unclear %.3f" % (
                      f, x["moving lines"], r_(x, "moving unclear", "moving written"), r_(x, "moving absent", "moving lines"),
                      x["unchanged lines"], r_(x, "unchanged unclear", "unchanged written"),
                      r_(x, "unchanged absent", "unchanged lines"), x["D wrong n"], r_(x, "D wrong unclear", "D wrong n"),
                      x["D right n"], r_(x, "D right unclear", "D right n")))
            for part, title in (("all", "moving lines"), ("tablewrong", "moving lines the TABLE gets wrong")):
                w("\n## %s, line set '%s', %s: committed (D-unclear wrote up/down/same) vs unclear" % (glab, lset, title))
                w("  %-18s | committed n: D-unclear  arm D  S1   TABLE | unclear n: arm D  S1   TABLE" % "scope")
                for f, x in rows:
                    p = part
                    w("  %-18s | %5d: %.3f  %.3f  %.3f  %.3f | %5d: %.3f  %.3f  %.3f" % (
                        f, x["%s com n" % p], r_(x, "%s com U" % p, "%s com n" % p), r_(x, "%s com D" % p, "%s com n" % p),
                        r_(x, "%s com S1" % p, "%s com n" % p), r_(x, "%s com TAB" % p, "%s com n" % p),
                        x["%s unc n" % p], r_(x, "%s unc D" % p, "%s unc n" % p), r_(x, "%s unc S1" % p, "%s unc n" % p),
                        r_(x, "%s unc TAB" % p, "%s unc n" % p)))
            if R:
                w("\n## %s, line set '%s': moving lines by the three arm-D runs -> D-unclear's unclear share" % (glab, lset))
                for f, x in rows:
                    w("  %-18s " % f + " | ".join("%s %4d: unclear %.3f" % (
                        gname, x["runs %s n" % gname], r_(x, "runs %s unclear" % gname, "runs %s n" % gname))
                        for gname in ("3 right", "3 wrong", "disagree")))
        w("\n## %s: verb x metric cells (headline moving lines), per family: top 8 by unclear lines | top 8 by "
          "committed-and-wrong lines" % glab)
        for f in gf:
            cf = {kk[1:]: v for kk, v in cells.items() if kk[0] == f}
            top_u = sorted(cf.items(), key=lambda kv: (-kv[1]["unclear"], kv[0]))[:8]
            top_w = sorted(cf.items(), key=lambda kv: (-kv[1]["committed wrong"], kv[0]))[:8]
            w("  %s" % f)
            w("    most unclear: " + "; ".join("%s %s %d/%d (arm D right on them %d)" % (
                v_[0], v_[1], c_["unclear"], c_["n"], c_["D right on unclear"]) for v_, c_ in top_u if c_["unclear"]))
            w("    most committed-wrong: " + "; ".join("%s %s %d wrong of %d committed" % (
                v_[0], v_[1], c_["committed wrong"], c_["committed"]) for v_, c_ in top_w if c_["committed wrong"]))
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("UNCLEAR_TABLE_DONE")


if __name__ == "__main__":
    main()

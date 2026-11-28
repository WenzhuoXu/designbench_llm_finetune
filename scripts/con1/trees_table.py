"""TREES as the no-physics comparator (CPU; con1-2m-rows, 11-28, parent's order after round 5).

    CON1_LIB=lib_v9 python trees_table.py --queries queries_v3_inv2cs.jsonl --qflags flags_v3_inv2cs.tsv \\
        --lflags line_flags_v3_inv2cs.tsv --comp comp_preds.pkl --comp-best comp_best.pkl --ref S1A,S1H --armd D8K \\
        --trees-all T_ALL.jsonl [T_ALL2.jsonl ...] --trees-obs main_preds_trees.jsonl --unclear DUNC_SUB300.jsonl \\
        [--reader facets|indep] [--boot 1000] --out REPORT.txt

TREES_all = trees_facets.py fit per family on every training-split transition (trees_all.sh, no observation
features); TREES_obs = the 11-25 fit on the stage-1 rows' states with the observation's own estimates (photonics,
engibench, circuit2; main/preds_trees.jsonl). Both answer the held-out-problem questions (the 8 training families).
Lines: true up/down, coupled metrics (not facets.DIRECT), no line flag, truth-applied unflagged questions; an absent
line or a non-applied answer is wrong (a TREES regime other than applied = wrong).
Per family and pooled (trained group):
  1. all moving lines: TREES_all, TREES_obs, TABLE, arm D, stage 1; D - TREES_all, D - TREES_obs (se: bootstrap over
     states, seed 0)
  2. the same on the lines the TABLE gets wrong
  3. Y2 = lines both TREES fits get wrong: size (and share of lines); arm D, stage 1, TABLE on Y2; also the size of
     each fit's own wrong set
  4. D-unclear (its 300-question run) on Y2 lines in subset_300: lines, unclear share, D-unclear on the committed
     lines, arm D on the unclear and on the committed ones; the same on the non-Y2 lines of the subset for reference
"""
import argparse
import collections
import json
import math
import os
import pickle
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/storage/wxu/con1/full_eval")
import dir_split as DS  # noqa: E402

F = DS.F


def load_trees(paths):
    out = {}
    for p in paths:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            out.setdefault((r["sid"], r["qi"]), r.get("facets") or {})
    return out


TREE_KEY = "dir_marg"   # --trees-key: 'dir_marg' (direction summed over its size bins, 11-28) or 'dir' (joint argmax)


def tree_dir(f, met):
    if not str(f.get("regime", "")).startswith("applied"):
        return None
    return (f.get(TREE_KEY) or {}).get(met)


def r_(x, a, b):
    return x[a] / x[b] if x[b] else float("nan")


def main():
    ap = argparse.ArgumentParser()
    for x in ("queries", "qflags", "lflags", "comp", "comp_best", "ref", "armd", "trees_obs", "unclear", "out"):
        ap.add_argument("--" + x.replace("_", "-"), required=True)
    ap.add_argument("--trees-all", nargs="+", required=True)
    ap.add_argument("--reader", choices=("facets", "indep"), default="facets")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--trees-key", choices=("dir_marg", "dir"), default="dir_marg")
    a = ap.parse_args()
    global TREE_KEY
    TREE_KEY = a.trees_key
    qs = {}
    for l in open(a.queries, encoding="utf-8"):
        q = json.loads(l)
        qs[q["sid"]] = q
    qflag = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(a.qflags) if l.strip()}
    lflag = {(l.split("\t")[0], int(l.split("\t")[1]), l.split("\t")[2]) for l in open(a.lflags) if l.strip()}
    comp = pickle.load(open(a.comp, "rb"))
    best = pickle.load(open(a.comp_best, "rb"))
    D = DS.load(a.armd)
    S1 = {}
    for p in a.ref.split(","):
        S1.update(DS.load(p))
    TA, TO = load_trees(a.trees_all), load_trees([a.trees_obs])
    U = DS.load(a.unclear)
    keys = sorted(k for k in D if k in S1 and k[0] in qs and qs[k[0]]["group"] == "heldout_problem")
    miss = collections.Counter()
    S = collections.defaultdict(collections.Counter)                  # (family, sid)
    for k in keys:
        q = qs[k[0]]
        m = q["moves"][k[1]]
        if k in qflag or m["verdict"] == "refused":
            continue
        fam = q["variant"]
        if k not in TA:
            miss["no TREES_all answer"] += 1
        if k not in TO:
            miss["no TREES_obs answer"] += 1
        vd, _, dd = DS.read(D[k].get("text"), "dir", q, a.reader)
        vs, _, ds = DS.read(S1[k].get("text"), S1[k].get("target", "facetm"), q, a.reader)
        uk = U.get(k)
        if uk is not None:
            vu, _, du = DS.read(uk.get("text"), "dirunc", q, a.reader)
        for met, b0 in q["metrics0"].items():
            av = m["metrics_after"].get(met)
            if not (isinstance(av, (int, float)) and isinstance(b0, (int, float))) or met in F.DIRECT.get(fam, set()) \
                    or (k[0], k[1], met) in lflag:
                continue
            td = DS.tdir(float(b0), float(av))
            if td == "same":
                continue
            ok = {"TA": tree_dir(TA.get(k, {}), met) == td, "TO": tree_dir(TO.get(k, {}), met) == td,
                  "TAB": comp.get((k, met), {}).get(best.get(fam)) == td,
                  "D": vd == "applied" and dd.get(met) == td, "S1": vs == "applied" and ds.get(met) == td}
            c = S[(fam, k[0])]
            y2 = not ok["TA"] and not ok["TO"]
            for part, cond in (("all", True), ("tabwrong", not ok["TAB"]), ("y2", y2),
                               ("TAwrong", not ok["TA"]), ("TOwrong", not ok["TO"])):
                if not cond:
                    continue
                c[part + " n"] += 1
                for who, v in ok.items():
                    c["%s %s" % (part, who)] += v
            if uk is not None:
                wu = du.get(met) if vu == "applied" and met in du else None
                for part, cond in (("sub y2", y2), ("sub noty2", not y2)):
                    if not cond:
                        continue
                    c[part + " n"] += 1
                    if wu is None:
                        c[part + " absent"] += 1
                    elif wu == "unclear":
                        c[part + " unc"] += 1
                        c[part + " unc D"] += ok["D"]
                    else:
                        c[part + " com"] += 1
                        c[part + " com U"] += wu == td
                        c[part + " com D"] += ok["D"]
    fams = sorted({f for f, _ in S})

    def cells(fs):
        return [S[k] for k in sorted(S) if k[0] in fs]

    def boot(cs, fn, needed):
        tot = sum(cs, collections.Counter())
        pt = fn(tot)
        if len(cs) < 2:
            return pt, float("nan")
        V = np.array([[c[x] for x in needed] for c in cs], dtype=float)
        idx = np.random.default_rng(0).integers(0, len(cs), size=(a.boot, len(cs)))
        dr = [fn(collections.Counter(dict(zip(needed, row)))) for row in V[idx].sum(axis=1)]
        dr = [x for x in dr if not math.isnan(x)]
        return pt, (statistics.pstdev(dr) if len(dr) > 1 else float("nan"))

    out = []
    w = out.append
    w("# trees_table, reader %s; TREES read-out '%s'; arm D %s; TREES_all %s; TREES_obs %s; D-unclear %s; %s" % (
        a.reader, a.trees_key, a.armd, a.trees_all, a.trees_obs, a.unclear, dict(miss) or "every question has both TREES answers"))
    scopes = [(f, [f]) for f in fams] + [("POOLED trained", fams)]
    for part, title in (("all", "all moving lines"), ("tabwrong", "moving lines the TABLE gets wrong"),
                        ("y2", "Y2 = moving lines both TREES fits get wrong")):
        w("\n## %s: accuracy; D - TREES_all (se), D - TREES_obs (se), D - S1 (se)" % title)
        w("  %-16s %6s | TREES_all TREES_obs TABLE  arm D  S1    | D-TA (se)       D-TO (se)       D-S1 (se)" % ("scope", "lines"))
        for sc, fs in scopes:
            cs = cells(fs)
            t = sum(cs, collections.Counter())
            n = t[part + " n"]
            if not n:
                continue
            nd = [part + " n"] + ["%s %s" % (part, x) for x in ("TA", "TO", "D", "S1")]
            d1 = boot(cs, lambda c: r_(c, part + " D", part + " n") - r_(c, part + " TA", part + " n"), nd)
            d2 = boot(cs, lambda c: r_(c, part + " D", part + " n") - r_(c, part + " TO", part + " n"), nd)
            d3 = boot(cs, lambda c: r_(c, part + " D", part + " n") - r_(c, part + " S1", part + " n"), nd)
            extra = ""
            if part == "y2":
                extra = " | Y2 share of all lines %.3f; TREES_all wrong %d, TREES_obs wrong %d" % (
                    n / max(1, t["all n"]), t["TAwrong n"], t["TOwrong n"])
            w("  %-16s %6d | %.3f     %.3f     %.3f  %.3f  %.3f | %+.3f (%.3f) %+.3f (%.3f) %+.3f (%.3f)%s" % (
                sc, n, r_(t, part + " TA", part + " n"), r_(t, part + " TO", part + " n"), r_(t, part + " TAB", part + " n"),
                r_(t, part + " D", part + " n"), r_(t, part + " S1", part + " n"), d1[0], d1[1], d2[0], d2[1], d3[0], d3[1],
                extra))
    w("\n## D-unclear (300-question run) on the subset_300 lines: Y2 vs not Y2 -> lines, absent, unclear share, "
      "D-unclear on committed, arm D on committed / on unclear")
    for sc, fs in scopes:
        t = sum(cells(fs), collections.Counter())
        parts = []
        for p, lab in (("sub y2", "Y2"), ("sub noty2", "not Y2")):
            wr = t[p + " n"] - t[p + " absent"]
            parts.append("%s %d: absent %d, unclear %.3f, committed %d: D-unclear %.3f arm D %.3f | unclear %d: arm D %.3f" % (
                lab, t[p + " n"], t[p + " absent"], t[p + " unc"] / wr if wr else float("nan"), t[p + " com"],
                r_(t, p + " com U", p + " com"), r_(t, p + " com D", p + " com"), t[p + " unc"], r_(t, p + " unc D", p + " unc")))
        if t["sub y2 n"] + t["sub noty2 n"]:
            w("  %-16s %s" % (sc, " || ".join(parts)))
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("TREES_TABLE_DONE")


if __name__ == "__main__":
    main()

"""Per-metric evidence for the answerability decision (CPU; coordinator's order 11-30, the corrected criterion: remove a
metric only when its direction cannot be inferred from the printed information).

    python per_metric_evidence.py base --queries Q --qflags QF --lflags LF --armd D [--rep R2 R3 --subset S] \\
        [--s1 S1a,S1b] [--comp comp_preds.pkl --comp-best comp_best.pkl] --out OUT.tsv
    python per_metric_evidence.py teacher --queries Q --qflags QF --lflags LF --select select.jsonl \\
        --answers ANSWERS.jsonl --out OUT.tsv

Lines: true up/down lines ('same' within 1e-5 relative) of truth-applied questions without a question flag (no-op,
off-range) and without an existing line flag in LF (exogenous / categorical / subthreshold; give the file WITHOUT
needs_solve, so every metric is judged), every metric (facets.DIRECT included, marked). Reader: facets.pred_facets(text,
'dir', q) (CON1_LIB); a missing line or a non-applied answer = 'none' (wrong).
base:    per (family, metric): lines; arm D accuracy and its 'same' / 'none' shares; majority-direction share (the
         better of always-up / always-down on these lines); stage 1 and TABLE (the attack check's best leave-one-
         problem-out no-physics table) accuracy when given; on the --subset questions with an answer in arm D and every
         --rep run: lines, accuracy of each run, the share with the same word in all runs and the accuracy on those.
teacher: per (family, metric) over the selected questions (teach1 select.jsonl, every metric): lines, teacher accuracy,
         abstentions (the answer's line for the metric holds a word such as undetermined / unknown / cannot / not
         determined / indeterminate / unclear instead of up / down / same), accuracy on the lines answered with a word,
         and the same on the lines arm D got wrong.
"""
import argparse
import collections
import json
import os
import pickle
import re
import sys

sys.path.insert(0, os.environ.get("CON1_LIB", os.path.dirname(os.path.abspath(__file__))))
import facets as F  # noqa: E402

ABST = re.compile(r"undetermin|unknown|cannot|can't|not determin|indetermin|unclear|unverified|depends|same or ",
                  re.I)


def tdir(b, a):
    return "same" if abs(a - b) <= max(1e-5 * abs(b), 1e-12) else ("up" if a > b else "down")


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def load(p):
    out = {}
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("pass", "zero") == "zero" and not str(r.get("finish", "")).startswith("error"):
            out.setdefault((r["sid"], int(r["qi"])), r)
    return out


def words(text, q):
    pf = F.pred_facets(text, "dir", q)
    return dict(pf.get("dir") or {}) if pf["regime"].startswith("applied") else {}


def lines_of(Q, qflag, lflag):
    """(sid, qi) -> {metric: true direction} over true up/down lines (every metric)."""
    out = {}
    for sid, q in Q.items():
        for j, m in enumerate(q["moves"]):
            if m["verdict"] == "refused" or not m.get("metrics_after") or (sid, j) in qflag:
                continue
            L = {}
            for k, b in q["metrics0"].items():
                a = m["metrics_after"].get(k)
                if num(a) and num(b) and (sid, j, k) not in lflag:
                    td = tdir(float(b), float(a))
                    if td != "same":
                        L[k] = td
            if L:
                out[(sid, j)] = L
    return out


def common(a):
    Q = {}
    for l in open(a.queries, encoding="utf-8"):
        q = json.loads(l)
        Q[q["sid"]] = q
    qflag = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(a.qflags) if l.strip()}
    lflag = {(l.split("\t")[0], int(l.split("\t")[1]), l.split("\t")[2]) for l in open(a.lflags) if l.strip()}
    return Q, lines_of(Q, qflag, lflag)


def cmd_base(a):
    Q, H = common(a)
    D = load(a.armd)
    reps = [load(p) for p in (a.rep or [])]
    sub = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(a.subset) if l.strip()} if a.subset else set()
    S1 = {}
    for p in (a.s1.split(",") if a.s1 else []):
        S1.update(load(p))
    comp = pickle.load(open(a.comp, "rb")) if a.comp else None
    best = pickle.load(open(a.comp_best, "rb")) if a.comp_best else None
    C = collections.defaultdict(collections.Counter)
    for key in sorted(H):
        if key not in D:
            continue
        q = Q[key[0]]
        f = q["variant"]
        wd = words(D[key].get("text"), q)
        ws1 = words(S1[key].get("text"), q) if key in S1 else None
        three = bool(reps) and key in sub and all(key in R for R in reps)
        wr = [words(R[key].get("text"), q) for R in reps] if three else None
        for k, td in H[key].items():
            c = C[(f, k)]
            c["n"] += 1
            w = wd.get(k, "none")
            c["d"] += w == td
            c["d_same"] += w == "same"
            c["d_none"] += w == "none"
            c["up"] += td == "up"
            if ws1 is not None:
                c["s1_n"] += 1
                c["s1"] += ws1.get(k, "none") == td
            if comp is not None:
                cp = comp.get((key, k))
                if cp is not None and best.get(f) in cp:
                    c["tab_n"] += 1
                    c["tab"] += cp[best[f]] == td
            if three:
                ws = [w] + [x.get(k, "none") for x in wr]
                c["r_n"] += 1
                for i, x in enumerate(ws):
                    c["r%d" % i] += x == td
                if len(set(ws)) == 1:
                    c["r_stable"] += 1
                    c["r_stable_right"] += w == td
    with open(a.out, "w") as fo:
        fo.write("family\tmetric\tdirect\tlines\tD_acc\tD_same\tD_none\tmajority\tS1_acc\tTABLE_acc\t"
                 "rep_lines\trep_accs\tstable_share\tstable_acc\n")
        for (f, k), c in sorted(C.items()):
            n = c["n"]
            r = lambda x, d: "%.3f" % (x / d) if d else "-"  # noqa: E731
            accs = "/".join(r(c["r%d" % i], c["r_n"]) for i in range(1 + len(reps))) if c["r_n"] else "-"
            fo.write("%s\t%s\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%d\t%s\t%s\t%s\n" % (
                f, k, int(k in F.DIRECT.get(f, set())), n, r(c["d"], n), r(c["d_same"], n), r(c["d_none"], n),
                r(max(c["up"], n - c["up"]), n), r(c["s1"], c["s1_n"]), r(c["tab"], c["tab_n"]), c["r_n"], accs,
                r(c["r_stable"], c["r_n"]), r(c["r_stable_right"], c["r_stable"])))
    print("per_metric_evidence base: %d (family, metric) rows -> %s" % (len(C), a.out))


def cmd_teacher(a):
    Q, H = common(a)
    sel = [json.loads(l) for l in open(a.select)]
    ans = {}
    for l in open(a.answers, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            ans.setdefault(r["qid"], r.get("text") or "")
    C = collections.defaultdict(collections.Counter)
    for s in sel:
        key = (s["sid"], s["qi"])
        if key not in H or s["qid"] not in ans:
            continue
        q = Q[s["sid"]]
        f = q["variant"]
        text = ans[s["qid"]]
        w = words(text, q)
        dwrong = {ln["metric"] for ln in s["a"]}
        for k, td in H[key].items():
            c = C[(f, k)]
            c["n"] += 1
            ab = any(ABST.search(ln) for ln in text.splitlines()
                     if re.match(r"^[\s\-\*`]*%s\b" % re.escape(k), ln))
            c["abst"] += ab
            x = w.get(k, "none")
            c["right"] += x == td
            if x in ("up", "down", "same"):
                c["worded"] += 1
                c["worded_right"] += x == td
            if k in dwrong:
                c["dw_n"] += 1
                c["dw_right"] += x == td
    with open(a.out, "w") as fo:
        fo.write("family\tmetric\tlines\tteacher_acc\tabstain_share\tworded\tacc_worded\tDwrong_lines\tacc_on_Dwrong\n")
        for (f, k), c in sorted(C.items()):
            r = lambda x, d: "%.3f" % (x / d) if d else "-"  # noqa: E731
            fo.write("%s\t%s\t%d\t%s\t%s\t%d\t%s\t%d\t%s\n" % (
                f, k, c["n"], r(c["right"], c["n"]), r(c["abst"], c["n"]), c["worded"], r(c["worded_right"], c["worded"]),
                c["dw_n"], r(c["dw_right"], c["dw_n"])))
    print("per_metric_evidence teacher: %d (family, metric) rows -> %s" % (len(C), a.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base")
    for x in ("queries", "qflags", "lflags", "armd", "out"):
        b.add_argument("--" + x, required=True)
    b.add_argument("--rep", nargs="*")
    b.add_argument("--subset")
    b.add_argument("--s1")
    b.add_argument("--comp")
    b.add_argument("--comp-best")
    t = sub.add_parser("teacher")
    for x in ("queries", "qflags", "lflags", "select", "answers", "out"):
        t.add_argument("--" + x, required=True)
    a = ap.parse_args()
    (cmd_base if a.cmd == "base" else cmd_teacher)(a)


if __name__ == "__main__":
    main()

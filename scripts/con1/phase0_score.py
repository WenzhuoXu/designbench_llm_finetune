"""Phase 0 score (CPU, drc): SIB vs NOSIB vs arm D vs copiers of the shown sibling results (trimmed design, 11-30).

    python phase0_score.py --questions build/questions.jsonl --queries Q --states test_states.jsonl.gz \\
        --sib preds_sib.jsonl --nosib preds_nosib.jsonl [--reps R1 R2 --subset subset_300.tsv] \\
        [--k4s preds_k4s.jsonl] [--boot 2000] --out REPORT.txt

Lines: each question's headline lines (questions.jsonl 'H': true up/down, coupled metric, no line flag incl. the
needs_solve flags). Reader: facets.pred_facets(text, 'dir', q) (CON1_LIB); a missing line or a non-applied answer =
wrong. Line sets:
  dwrong   lines arm D's stored main run got wrong
  all3     lines wrong in arm D's main run and both stored temperature-0 repeats (300-question subset questions only)
  main     dwrong lines of questions outside that subset (the stored main run is the independent run)
  copywrong  dwrong lines on which every copier is wrong
  nosameverb dwrong lines of questions with no shown sibling of the asked verb
Predictors: D (stored main), NOSIB (fresh run, same settings), SIB (siblings shown), and CPU copiers of SIB's shown
siblings (their true directions):
  copy_same_type  copy_type.py's rule: the last shown sibling of the same type (verb, sign of the argument change), else
                  of the same verb, else the last shown
  copy_verb_near  the shown sibling of the same verb whose first argument is nearest the asked move's (numeric; ties:
                  the earlier); none when no same-verb sibling is shown
  copy_mode       per metric the most frequent direction over all shown siblings (ties: the earlier)
  copy_table      within-state verb x metric table from the shown siblings: the most frequent direction of the metric
                  among siblings of the asked verb; none when there is no such sibling
  best_copier     right when any copier is right
Diffs: SIB - NOSIB, SIB - D, SIB - best_copier, SIB - max(NOSIB, best_copier) (max of the group accuracies within each
draw); se and 95% interval by a paired bootstrap over questions (resampled within family). Groups: trained (frame3d2,
seir2, circuit2, traffic2, grid2), never-trained without molopt (thermal2, inventory2), molopt apart.
Gate (coordinator): K4S runs only if SIB - max(NOSIB, best_copier) on the dwrong lines AND SIB - NOSIB on the copywrong
lines are >= .05 with a 2-se lower bound > 0, in at least one group.
K4S (when given): on the dwrong lines, share with >= 1 of 4 samples right (uniform guess over three words: .80) and the
mean sample accuracy.
"""
import argparse
import collections
import gzip
import json
import os
import random
import re
import sys

sys.path.insert(0, os.environ.get("CON1_LIB", os.path.dirname(os.path.abspath(__file__))))
import facets as F  # noqa: E402
import copy_type as CT  # noqa: E402

TRAINED = ("frame3d2", "seir2", "circuit2", "traffic2", "grid2")


def group_of(f):
    return "trained" if f in TRAINED else ("molopt" if f == "molopt" else "never-trained (no molopt)")


def load(p, many=False):
    out = collections.defaultdict(dict) if many else {}
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if str(r.get("finish", "")).startswith("error"):
            continue
        if many:
            out[r["sid"]].setdefault(int(r.get("sample", 1)) if r.get("seed") is None else int(r["seed"]), r)
        else:
            out.setdefault(r["sid"] if "|" in r["sid"] else (r["sid"], int(r["qi"])), r)
    return out


def first_num(move):
    m = re.match(r"\s*\w+\(\s*([-+]?\d+(?:\.\d+)?)", move)
    return float(m.group(1)) if m else None


def mode(votes):
    votes = [v for v in votes if v]
    if not votes:
        return "none"
    c = collections.Counter(votes)
    return max(c, key=lambda w: (c[w], -votes.index(w)))


def main():
    ap = argparse.ArgumentParser()
    for x in ("questions", "queries", "states", "sib", "nosib", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--reps", nargs="*", default=[])
    ap.add_argument("--subset")
    ap.add_argument("--k4s")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    X = [json.loads(l) for l in open(a.questions, encoding="utf-8")]
    need = {x["sid"] for x in X}
    Q = {}
    for l in open(a.queries, encoding="utf-8"):
        q = json.loads(l)
        if q["sid"] in need:
            Q[q["sid"]] = q
    M = {}
    for l in gzip.open(a.states, "rt", encoding="utf-8"):
        st = json.loads(l)
        if st["sid"] in need:
            for m in st["moves"]:
                M[(st["sid"], m["move"])] = m
    verb_of, sign_of, _ = CT.review_type_fns("value")
    typ = lambda m: (verb_of(m), sign_of(m))  # noqa: E731
    SIB, NOS = load(a.sib), load(a.nosib)
    REPS = [load(p) for p in a.reps]
    sub = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(a.subset) if l.strip()} if a.subset else set()
    K4 = load(a.k4s, many=True) if a.k4s else None
    rows, think = [], collections.Counter()
    for x in X:
        key = x["qid"]
        if key not in SIB or key not in NOS:
            continue
        q = Q[x["sid"]]
        asked = q["moves"][x["qi"]]

        def words(r):
            pf = F.pred_facets(r.get("text"), "dir", q)
            return dict(pf.get("dir") or {}) if pf["regime"].startswith("applied") else {}
        ws, wn = words(SIB[key]), words(NOS[key])
        three = bool(REPS) and (x["sid"], x["qi"]) in sub and all((x["sid"], x["qi"]) in R for R in REPS)
        wr = [words(R[(x["sid"], x["qi"])]) for R in REPS] if three else None
        sibs = x["sib"]
        recs = [M.get((x["sid"], s["move"]), {"move": s["move"]}) for s in sibs]
        va = verb_of(asked)
        same_t = [i for i, r in enumerate(recs) if typ(r) == typ(asked)]
        same_v = [i for i, r in enumerate(recs) if verb_of(r) == va]
        cst = sibs[(same_t or same_v or [len(sibs) - 1])[-1]]["dirs"]
        an = first_num(asked["move"])
        near = None
        if same_v:
            near = min(same_v, key=lambda i: (abs((first_num(sibs[i]["move"]) or 0) - (an or 0))
                                              if an is not None and first_num(sibs[i]["move"]) is not None else 1e18, i))
        kw = [K4[key][s] for s in sorted(K4[key])] if K4 is not None and key in K4 else None
        kwords = [words(r) for r in kw] if kw else None
        r = {"family": x["family"], "group": group_of(x["family"]), "lines": []}
        for k, td in x["H"].items():
            c = {"copy_same_type": cst.get(k, "none") == td,
                 "copy_verb_near": (sibs[near]["dirs"].get(k, "none") == td) if near is not None else False,
                 "copy_mode": mode([s["dirs"].get(k) for s in sibs]) == td,
                 "copy_table": (mode([sibs[i]["dirs"].get(k) for i in same_v]) == td) if same_v else False}
            dw = x["armd"][k] != td
            ln = dict(c, best_copier=any(c.values()), D=not dw, NOSIB=wn.get(k, "none") == td,
                      SIB=ws.get(k, "none") == td, dwrong=dw,
                      all3=dw and three and all(w.get(k, "none") != td for w in wr),
                      main=dw and not three, copywrong=dw and not any(c.values()), nosameverb=dw and not same_v)
            if kwords is not None and len(kwords) == 4:
                right = sum(w.get(k, "none") == td for w in kwords)
                ln.update(k4_any=right >= 1, k4_mean=right / 4.0, k4=True)
            r["lines"].append(ln)
        tk = SIB[key].get("think") or ""
        exact = any(s["move"] in tk for s in sibs)
        think[r["group"] + "|n"] += 1
        think[r["group"] + "|exact"] += exact
        rows.append(r)
    P = ("D", "NOSIB", "SIB", "copy_same_type", "copy_verb_near", "copy_mode", "copy_table", "best_copier")

    def acc(rs, p, ls_key):
        ls = [l for r in rs for l in r["lines"] if (ls_key is None or l[ls_key])]
        return (sum(l[p] for l in ls) / len(ls), len(ls)) if ls else (float("nan"), 0)

    def boot(rs, fn):
        by = collections.defaultdict(list)
        for r in rs:
            by[r["family"]].append(r)
        rng = random.Random(0)
        vals = []
        for _ in range(a.boot):
            v = fn([r for f in sorted(by) for r in (rng.choice(by[f]) for _ in by[f])])
            if v == v:
                vals.append(v)
        if len(vals) < 2:
            return float("nan"), float("nan"), float("nan")
        vals.sort()
        m = sum(vals) / len(vals)
        se = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        return se, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]

    groups = ["trained", "never-trained (no molopt)", "molopt"]
    out = ["# phase0_score: %d questions with SIB and NOSIB answers (of %d); reps %s" % (len(rows), len(X), a.reps)]
    scopes = [("family " + f, [r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})]
    scopes += [("group " + g, [r for r in rows if r["group"] == g]) for g in groups]
    gate = collections.defaultdict(dict)
    for ls_key, name in ((None, "ALL headline lines"), ("dwrong", "ARM-D-WRONG lines (main run)"),
                         ("all3", "wrong in ALL THREE stored T0 runs (300 subset)"),
                         ("main", "arm-D-wrong lines outside the 300 subset"),
                         ("copywrong", "COPY-WRONG lines (arm-D-wrong, every copier wrong)"),
                         ("nosameverb", "arm-D-wrong lines, NO same-verb sibling shown")):
        out.append("\n## %s: accuracy" % name)
        out.append("%-34s %6s | %s" % ("scope", "lines", "  ".join("%-14s" % p for p in P)))
        for sc, rs in scopes:
            n = acc(rs, "D", ls_key)[1]
            if n:
                out.append("%-34s %6d | %s" % (sc, n, "  ".join("%-14.3f" % acc(rs, p, ls_key)[0] for p in P)))
        out.append("  differences (paired bootstrap over questions: se, 95%):")
        for sc, rs in scopes:
            if not acc(rs, "D", ls_key)[1]:
                continue
            cells = []
            for other in ("NOSIB", "D", "best_copier", "MAX"):
                if other == "MAX":
                    fn = lambda rr, k=ls_key: acc(rr, "SIB", k)[0] - max(acc(rr, "NOSIB", k)[0], acc(rr, "best_copier", k)[0])  # noqa: E731
                    lab = "SIB-max(NOSIB,best)"
                else:
                    fn = lambda rr, o=other, k=ls_key: acc(rr, "SIB", k)[0] - acc(rr, o, k)[0]  # noqa: E731
                    lab = "SIB-" + other
                pt = fn(rs)
                se, lo, hi = boot(rs, fn)
                cells.append("%s %+.3f (se %.3f, [%+.3f, %+.3f])" % (lab, pt, se, lo, hi))
                if sc.startswith("group "):
                    gate[(sc[6:], ls_key, other)] = (pt, se)
            out.append("    %-32s " % sc + " | ".join(cells))
    out.append("\n## gate: K4S runs if SIB - max(NOSIB, best) on arm-D-wrong lines AND SIB - NOSIB on copy-wrong lines "
               "are >= .05 with 2-se lower bound > 0, in at least one group")
    passed = False
    for g in groups:
        ok = True
        parts = []
        for ls_key, other in (("dwrong", "MAX"), ("copywrong", "NOSIB")):
            pt, se = gate.get((g, ls_key, other), (float("nan"), float("nan")))
            good = pt == pt and pt >= 0.05 and pt - 2 * se > 0
            ok = ok and good
            parts.append("%s %s %+.3f (lower 2se %+.3f) %s" % (ls_key, "SIB-max" if other == "MAX" else "SIB-NOSIB",
                                                               pt, pt - 2 * se, "ok" if good else "MISS"))
        passed = passed or ok
        out.append("  %-26s %s -> %s" % (g, "; ".join(parts), "PASS" if ok else "miss"))
    out.append("GATE: %s" % ("PASS (K4S runs)" if passed else "MISS (cancel K4S)"))
    out.append("\n## SIB think blocks that name a shown move exactly")
    for g in groups:
        n = think[g + "|n"]
        out.append("  %-26s %3d answers: %.3f" % (g, n, think[g + "|exact"] / max(1, n)))
    if K4 is not None:
        out.append("\n## K4S (siblings shown, T 0.8, 4 samples) on arm-D-wrong lines: >= 1 of 4 right (uniform .80), mean")
        for sc, rs in scopes:
            ls = [l for r in rs for l in r["lines"] if l["dwrong"] and l.get("k4")]
            if ls:
                out.append("  %-34s lines %4d  >=1 right %.3f  mean %.3f" % (
                    sc, len(ls), sum(l["k4_any"] for l in ls) / len(ls), sum(l["k4_mean"] for l in ls) / len(ls)))
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("PHASE0_SCORE_DONE")


if __name__ == "__main__":
    main()

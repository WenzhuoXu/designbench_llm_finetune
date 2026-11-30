"""Phase 0 score (CPU, drc): SIB vs SHUF vs arm D vs copiers of the shown sibling results.

    python phase0_score.py --questions build/questions.jsonl --queries Q --states test_states.jsonl.gz \\
        --sib preds_sib.jsonl --shuf preds_shuf.jsonl [--boot 2000] --out REPORT.txt

Lines: each question's headline lines (questions.jsonl 'H': true up/down, coupled metric, no line flag incl. the
needs_solve flags), all of them and those arm D's main answer got wrong. Reader: facets.pred_facets(text, 'dir', q)
(CON1_LIB); a missing line or a non-applied answer = wrong.
Predictors: D (arm D's stored word), SIB, SHUF, and CPU copiers of SIB's shown siblings (their true directions):
  copy_same_type  copy_type.py's rule on the shown block: the last shown sibling of the same type (verb, sign of the
                  argument change: copy_type.review_type_fns('value')), else of the same verb, else the last shown
  copy_any        per metric the most frequent direction among the shown siblings (ties: the earlier in the block)
  best_copier     per line right when either copier is right
Diffs: SIB - D, SIB - SHUF, SIB - best_copier and SIB - max(D, SHUF, best_copier) (the max of the three group
accuracies within each draw); 95% interval and se by a paired bootstrap over questions (resampled within family).
Kill line (coordinator): on arm-D-wrong lines, SIB - max(D, SHUF, best copier) < .05 or its 2-se lower bound <= 0,
in both groups (trained, never-trained).
Think check: share of SIB answers whose think block names a shown move (the exact move text, or its verb with the same
first argument).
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


def load(p):
    out = {}
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if not str(r.get("finish", "")).startswith("error"):
            out.setdefault(r["sid"], r)
    return out


def main():
    ap = argparse.ArgumentParser()
    for x in ("questions", "queries", "states", "sib", "shuf", "out"):
        ap.add_argument("--" + x, required=True)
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
    SIB, SHUF = load(a.sib), load(a.shuf)
    rows, think = [], collections.Counter()
    for x in X:
        key = x["qid"]
        if key not in SIB or key not in SHUF:
            continue
        q = Q[x["sid"]]
        asked = q["moves"][x["qi"]]

        def words(r):
            pf = F.pred_facets(r.get("text"), "dir", q)
            return dict(pf.get("dir") or {}) if pf["regime"].startswith("applied") else {}
        ws, wh = words(SIB[key]), words(SHUF[key])
        sibs = x["sib"]
        recs = [M.get((x["sid"], s["move"]), {"move": s["move"]}) for s in sibs]
        ta = typ(asked)
        same_t = [i for i, r in enumerate(recs) if typ(r) == ta]
        same_v = [i for i, r in enumerate(recs) if verb_of(r) == verb_of(asked)]
        pick = (same_t or same_v or [len(sibs) - 1])[-1]
        cst = sibs[pick]["dirs"]
        r = {"family": x["family"], "group": "trained" if x["family"] in TRAINED else "never-trained", "lines": []}
        for k, td in x["H"].items():
            votes = [s["dirs"].get(k) for s in sibs if s["dirs"].get(k)]
            cnt = collections.Counter(votes)
            any_ = max(cnt, key=lambda w: (cnt[w], -votes.index(w))) if votes else "none"
            c1 = cst.get(k, "none") == td
            c2 = any_ == td
            r["lines"].append({"dwrong": x["armd"][k] != td, "D": x["armd"][k] == td, "SIB": ws.get(k, "none") == td,
                               "SHUF": wh.get(k, "none") == td, "copy_same_type": c1, "copy_any": c2,
                               "best_copier": c1 or c2})
        tk = SIB[key].get("think") or ""
        exact = any(s["move"] in tk for s in sibs)
        loose = exact or any(re.search(re.escape(s["move"].split("(")[0]) + r"\(\s*" +
                                       re.escape(s["move"].split("(", 1)[1].split(",")[0].strip().rstrip(")")), tk)
                             for s in sibs)
        think[r["group"] + " n"] += 1
        think[r["group"] + " exact"] += exact
        think[r["group"] + " loose"] += loose
        think["%s %s" % (r["group"], SIB[key].get("think_end"))] += 1
        rows.append(r)
    P = ("D", "SIB", "SHUF", "copy_same_type", "copy_any", "best_copier")

    def acc(rs, p, dw):
        ls = [l for r in rs for l in r["lines"] if (l["dwrong"] or not dw)]
        return (sum(l[p] for l in ls) / len(ls), len(ls)) if ls else (float("nan"), 0)

    def boot(rs, fn):
        by = collections.defaultdict(list)
        for r in rs:
            by[r["family"]].append(r)
        rng = random.Random(0)
        vals = []
        for _ in range(a.boot):
            pick = [r for f in sorted(by) for r in (rng.choice(by[f]) for _ in by[f])]
            v = fn(pick)
            if v == v:
                vals.append(v)
        vals.sort()
        m = sum(vals) / len(vals)
        se = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        return se, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]

    out = ["# phase0_score: %d questions with both SIB and SHUF answers (of %d)" % (len(rows), len(X))]
    scopes = [("family " + f, [r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})]
    scopes += [("group trained", [r for r in rows if r["group"] == "trained"]),
               ("group never-trained", [r for r in rows if r["group"] == "never-trained"])]
    for dw, name in ((False, "ALL headline lines"), (True, "ARM-D-WRONG lines")):
        out.append("\n## %s: accuracy (lines)" % name)
        out.append("%-24s %6s | %s" % ("scope", "lines", "  ".join("%-14s" % p for p in P)))
        for sc, rs in scopes:
            n = acc(rs, "D", dw)[1]
            out.append("%-24s %6d | %s" % (sc, n, "  ".join("%-14.3f" % acc(rs, p, dw)[0] for p in P)))
        out.append("\n## %s: differences, paired bootstrap over questions (se, 95%%)" % name)
        for sc, rs in scopes:
            if not rs:
                continue
            cells = []
            for other in ("D", "SHUF", "best_copier", "MAX"):
                if other == "MAX":
                    fn = lambda rr, dw=dw: acc(rr, "SIB", dw)[0] - max(acc(rr, p, dw)[0] for p in ("D", "SHUF", "best_copier"))  # noqa: E731
                else:
                    fn = lambda rr, o=other, dw=dw: acc(rr, "SIB", dw)[0] - acc(rr, o, dw)[0]  # noqa: E731
                pt = fn(rs)
                se, lo, hi = boot(rs, fn)
                cells.append("SIB-%s %+.3f (se %.3f, [%+.3f, %+.3f])" % ("max(D,SHUF,best)" if other == "MAX" else other,
                                                                         pt, se, lo, hi))
                if dw and sc.startswith("group") and other == "MAX":
                    kill = pt < 0.05 or pt - 2 * se <= 0
                    cells[-1] += " -> kill side" if kill else " -> passes"
            out.append("  %-22s " % sc + " | ".join(cells))
    out.append("\n## SIB think blocks that name a shown move (exact text / verb with the same first argument); think_end")
    for g in ("trained", "never-trained"):
        n = think[g + " n"]
        out.append("  %-14s %3d answers: exact %.3f, loose %.3f; %s" % (
            g, n, think[g + " exact"] / max(1, n), think[g + " loose"] / max(1, n),
            ", ".join("%s %d" % (k.split(" ", 1)[1], v) for k, v in sorted(think.items())
                      if k.startswith(g + " ") and k.split(" ", 1)[1] not in ("n", "exact", "loose"))))
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("PHASE0_SCORE_DONE")


if __name__ == "__main__":
    main()

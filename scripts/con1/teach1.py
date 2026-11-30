"""teach1 (coordinator's order 11-30): inputs for a teacher check on the consequence lines the base gets wrong.

    python teach1.py candidates --queries Q --qflags QF --lflags LF --armd D --rep R --subset S --out CAND.tsv
    python teach1.py words --queries Q --rep R2 --cand CAND.tsv            (prints 'sid<TAB>qi<TAB>metric<TAB>word')
    python teach1.py build --queries Q --qflags QF --lflags LF --armd D --rep R --rep2-words W.tsv --subset S \\
        --out DIR [--per-family 25] [--seed 0]
    python teach1.py check-prompts --prompts DIR/prompts.jsonl --armd D --tokenizer MODEL

Lines: arm D's headline set (arm_split.py / k4_table.py): truth applied, the question without a question flag (no-op,
off-range: QF), a coupled metric (not facets.DIRECT), no line flag (exogenous, categorical = thermal2 hotspot_node,
subthreshold: LF), true direction up or down ('same' within 1e-5 relative). Reader: arm D's, facets.pred_facets(text,
'dir', q); an answer that is not 'applied', or has no line for the metric, gives the word 'none' (wrong).
Base-wrong lines (a), per question:
  all3  the question is in the 300-question subset (S) and has an answer in all three temperature-0 runs (arm D main,
        the Orchard repeat R, the drc repeat R2): wrong in all three
  main  otherwise: wrong in arm D's main run
'candidates' lists the subset lines wrong in main and R (run on Orchard); 'words' gives R2's word on them (run on drc,
whose files are not copied off drc; the printed lines are relayed as text). (b) = headline lines of the selected
questions arm D's main run got right; (c) = all headline lines of the selected questions.
Selection: questions with >= 1 (a) line; per family --per-family of them: every all3-eligible question first (a
random sample of them if more), the rest a random sample of the main-eligible ones (random.Random('%d:%s' % (seed,
family)) on the questions sorted by (sid, qi)); all of them where fewer are eligible. --uniform: one random sample
over all eligible questions instead.
Outputs: DIR/select.jsonl (truth, lines, criterion, arm D's words: stays on Orchard), DIR/prompts.jsonl ({qid,
family, messages}: arm D's messages, v3 dir form, named metrics, no definitions; nothing else), counts on stdout.
"""
import argparse
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TEACH1_LIB", os.path.join(HERE, "lib")))
import facets as F  # noqa: E402  (arm D's reader, DIRECT)
import targets as T  # noqa: E402  (arm D's question text)


def tdir(b, a):
    return "same" if abs(a - b) <= max(1e-5 * abs(b), 1e-12) else ("up" if a > b else "down")


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def qid(sid, qi):
    return "%s|%d" % (sid, qi)


def load_queries(p):
    Q = {}
    for l in open(p, encoding="utf-8"):
        q = json.loads(l)
        Q[q["sid"]] = q
    return Q


def load_preds(p):
    out = {}
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("pass", "zero") == "zero" and not str(r.get("finish", "")).startswith("error"):
            out.setdefault((r["sid"], int(r["qi"])), r)
    return out


def load_flags(qf, lf):
    qflag = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(qf) if l.strip()}
    lflag = {(l.split("\t")[0], int(l.split("\t")[1]), l.split("\t")[2]) for l in open(lf) if l.strip()}
    return qflag, lflag


def headline(Q, qflag, lflag):
    """(sid, qi) -> {metric: true direction} over arm D's headline lines (questions with none left out)."""
    out = {}
    for sid, q in Q.items():
        direct = F.DIRECT.get(q["variant"], set())
        for j, m in enumerate(q["moves"]):
            if m["verdict"] == "refused" or not m.get("metrics_after") or (sid, j) in qflag:
                continue
            L = {}
            for k, b in q["metrics0"].items():
                a = m["metrics_after"].get(k)
                if not (num(a) and num(b)) or k in direct or (sid, j, k) in lflag:
                    continue
                td = tdir(float(b), float(a))
                if td != "same":
                    L[k] = td
            if L:
                out[(sid, j)] = L
    return out


def words(text, q):
    pf = F.pred_facets(text, "dir", q)
    if not pf["regime"].startswith("applied"):
        return {}, pf["regime"]
    return dict(pf.get("dir") or {}), pf["regime"]


def messages(q, j):
    """arm D's messages (think_client.py, --target dir --named-metrics --no-defined-terms)."""
    T.DEFINED_DEFAULT = False
    return [{"role": "system", "content": q["system"]},
            {"role": "user", "content": q["user"] + T.question("dir", q["moves"][j]["move"], True, sorted(q["metrics0"]))}]


def load_subset(p):
    return {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(p) if l.strip()}


def cmd_candidates(a):
    Q = load_queries(a.queries)
    qflag, lflag = load_flags(a.qflags, a.lflags)
    H = headline(Q, qflag, lflag)
    D, R, S = load_preds(a.armd), load_preds(a.rep), load_subset(a.subset)
    n = 0
    with open(a.out, "w") as fo:
        for key in sorted(S):
            if key not in H or key not in D or key not in R:
                continue
            q = Q[key[0]]
            wd, _ = words(D[key].get("text"), q)
            wr, _ = words(R[key].get("text"), q)
            for k, td in sorted(H[key].items()):
                if wd.get(k, "none") != td and wr.get(k, "none") != td:
                    fo.write("%s\t%d\t%s\n" % (key[0], key[1], k))
                    n += 1
    print("candidates: %d lines wrong in arm D main and the Orchard repeat (subset questions) -> %s" % (n, a.out))


def cmd_words(a):
    Q = load_queries(a.queries)
    R = load_preds(a.rep)
    for l in open(a.cand):
        if not l.strip():
            continue
        sid, qi, k = l.rstrip("\n").split("\t")
        key = (sid, int(qi))
        w = words(R[key].get("text"), Q[sid])[0].get(k, "none") if key in R else "MISSING"
        print("%s\t%s\t%s\t%s" % (sid, qi, k, w))


def cmd_build(a):
    Q = load_queries(a.queries)
    qflag, lflag = load_flags(a.qflags, a.lflags)
    H = headline(Q, qflag, lflag)
    D, R, S = load_preds(a.armd), load_preds(a.rep), load_subset(a.subset)
    W2 = {}
    for l in open(a.rep2_words):
        if l.strip():
            sid, qi, k, w = l.rstrip("\n").split("\t")
            W2[(sid, int(qi), k)] = w
    elig = collections.defaultdict(list)
    stat = collections.defaultdict(collections.Counter)
    for key in sorted(H):
        if key not in D:
            continue
        q = Q[key[0]]
        fam = q["variant"]
        wd, regd = words(D[key].get("text"), q)
        three = key in S and key in R
        wr = words(R[key].get("text"), q)[0] if three else {}
        A, B = [], []
        for k, td in sorted(H[key].items()):
            w0 = wd.get(k, "none")
            if w0 == td:
                B.append({"metric": k, "truth": td, "armd": w0})
                continue
            if three:
                w1, w2 = wr.get(k, "none"), W2.get((key[0], key[1], k))
                if w2 is None:                         # not a candidate: right in the Orchard repeat
                    if w1 != td:
                        raise SystemExit("line %s %s wrong in main and R but missing from the R2 words" % (key, k))
                    continue
                if w2 == "MISSING":
                    raise SystemExit("R2 has no answer for %s" % (key,))
                if w1 != td and w2 != td:
                    A.append({"metric": k, "truth": td, "armd": [w0, w1, w2]})
            else:
                A.append({"metric": k, "truth": td, "armd": [w0]})
        stat[fam]["headline_q"] += 1
        if A:
            elig[fam].append({"qid": qid(*key), "sid": key[0], "qi": key[1], "family": fam, "group": q["group"],
                              "move": q["moves"][key[1]]["move"], "criterion": "all3" if three else "main",
                              "armd_regime": regd, "a": A, "b": B,
                              "c": [{"metric": k, "truth": td} for k, td in sorted(H[key].items())]})
            stat[fam]["eligible_" + ("all3" if three else "main")] += 1
    os.makedirs(a.out, exist_ok=True)
    sel = []
    for fam in sorted(elig):
        pool = sorted(elig[fam], key=lambda r: (r["sid"], r["qi"]))
        rng = random.Random("%d:%s" % (a.seed, fam))
        if a.uniform:
            take = pool if len(pool) <= a.per_family else rng.sample(pool, a.per_family)
        else:                       # every all3-eligible question first (the stronger criterion), then main at random
            p3 = [r for r in pool if r["criterion"] == "all3"]
            pm = [r for r in pool if r["criterion"] == "main"]
            take = p3 if len(p3) <= a.per_family else rng.sample(p3, a.per_family)
            k = a.per_family - len(take)
            take += pm if len(pm) <= k else rng.sample(pm, k)
        sel += sorted(take, key=lambda r: (r["sid"], r["qi"]))
    with open(os.path.join(a.out, "select.jsonl"), "w") as fo:
        for r in sel:
            fo.write(json.dumps(r) + "\n")
    plen = collections.defaultdict(list)
    with open(os.path.join(a.out, "prompts.jsonl"), "w", encoding="utf-8") as fo:
        for r in sel:
            msgs = messages(Q[r["sid"]], r["qi"])
            plen[r["family"]].append(sum(len(m["content"]) for m in msgs))
            fo.write(json.dumps({"qid": r["qid"], "family": r["family"], "messages": msgs}, ensure_ascii=False) + "\n")
    print("# teach1 build: per family, eligible questions (criterion all3 / main) of headline questions; selected; "
          "(a) lines all3 / main; (b) lines; (c) lines; mean prompt chars")
    tot = collections.Counter()
    for fam in sorted(set(stat) | set(elig)):
        rs = [r for r in sel if r["family"] == fam]
        c = collections.Counter()
        for r in rs:
            c["q"] += 1
            c["a_" + r["criterion"]] += len(r["a"])
            c["b"] += len(r["b"])
            c["c"] += len(r["c"])
            c["q_" + r["criterion"]] += 1
        tot.update(c)
        st = stat[fam]
        print("  %-11s eligible %3d (%d / %d) of %4d | selected %2d%s | a %3d / %3d | b %3d | c %3d | prompt %6.0f" % (
            fam, st["eligible_all3"] + st["eligible_main"], st["eligible_all3"], st["eligible_main"], st["headline_q"],
            c["q"], "" if c["q"] >= a.per_family else " (all eligible)", c["a_all3"], c["a_main"], c["b"], c["c"],
            sum(plen[fam]) / max(1, len(plen[fam]))))
    allp = [x for v in plen.values() for x in v]
    print("  %-11s selected %d (all3 %d, main %d) | a %d / %d | b %d | c %d | prompt %.0f chars mean" % (
        "ALL", tot["q"], tot["q_all3"], tot["q_main"], tot["a_all3"], tot["a_main"], tot["b"], tot["c"],
        sum(allp) / max(1, len(allp))))
    print("TEACH1_BUILD_DONE")


def cmd_check_prompts(a):
    """the rendered token count of every prompt (the chat template's default rendering, as arm D's prompt_ids) against
    arm D's recorded prompt_tokens"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    D = load_preds(a.armd)
    ok = bad = 0
    for l in open(a.prompts, encoding="utf-8"):
        r = json.loads(l)
        sid, qi = r["qid"].rsplit("|", 1)
        ids = tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True)
        ids = list(ids if isinstance(ids, list) else ids["input_ids"])
        want = D[(sid, int(qi))].get("prompt_tokens")
        if len(ids) == want:
            ok += 1
        else:
            bad += 1
            print("  differs: %s rendered %d, arm D %s" % (r["qid"], len(ids), want))
    print("check-prompts: %d equal to arm D's prompt_tokens, %d differ" % (ok, bad))


def cmd_as_answers(a):
    """a preds file's answers to the selected questions as ANSWERS rows {qid, text} (scorer self-test)"""
    P = load_preds(a.preds)
    n = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for l in open(a.select):
            r = json.loads(l)
            p = P.get((r["sid"], r["qi"]))
            if p is not None:
                fo.write(json.dumps({"qid": r["qid"], "text": p.get("text")}, ensure_ascii=False) + "\n")
                n += 1
    print("as-answers: %d rows -> %s" % (n, a.out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("as-answers")
    for x in ("select", "preds", "out"):
        s.add_argument("--" + x, required=True)
    c = sub.add_parser("candidates")
    for x in ("queries", "qflags", "lflags", "armd", "rep", "subset", "out"):
        c.add_argument("--" + x, required=True)
    w = sub.add_parser("words")
    for x in ("queries", "rep", "cand"):
        w.add_argument("--" + x, required=True)
    b = sub.add_parser("build")
    for x in ("queries", "qflags", "lflags", "armd", "rep", "rep2-words", "subset", "out"):
        b.add_argument("--" + x, required=True)
    b.add_argument("--per-family", type=int, default=25)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--uniform", action="store_true", help="one random sample over all eligible questions of a family "
                   "(default: every all3-eligible question first, then main-eligible ones at random)")
    k = sub.add_parser("check-prompts")
    for x in ("prompts", "armd", "tokenizer"):
        k.add_argument("--" + x, required=True)
    a = ap.parse_args()
    {"candidates": cmd_candidates, "words": cmd_words, "build": cmd_build, "check-prompts": cmd_check_prompts,
     "as-answers": cmd_as_answers}[a.cmd](a)


if __name__ == "__main__":
    main()

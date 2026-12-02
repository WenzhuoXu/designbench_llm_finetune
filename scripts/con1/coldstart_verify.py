"""Cold-start stage A, the verifier (coordinator's build order 12-02): which teacher replies become training traces.

    python coldstart_verify.py --pool DIR/pool.jsonl.gz --replies R1.jsonl [R2.jsonl ...] --tokenizer MODEL \\
        --out DIR2 [--max-think-tokens 6000]

Replies: JSONL, one reply per line: {qid, text (the final answer), reasoning (the thinking text)}; any other keys
(model, draw, usage, ...) are carried through. A question's draws are its replies in file order (files in the given
order); a reply whose qid is not in the pool is counted and skipped.
Reading: facets.pred_facets(text, 'dir', q), the measurement's reader (phase0_score: a non-applied answer is wrong on
every line). A draw passes when all hold:
  applied    the answer reads as applied (VERDICT: applied; the asked moves are all applied)
  H          every headline line's word equals the simulator's direction
  feasible   FEASIBLE AFTER equals the simulator's (yes iff no constraint violated after the move)
  violated   the VIOLATED AFTER set equals the simulator's set
  complete   a word (up / down / same) for every named metric with a simulated value (the row's answer is re-rendered
             from these words, every named metric)
  think      the reasoning is non-empty and at most --max-think-tokens tokens (Qwen tokenizer, the student's)
Minority questions (>= 1 minority H line, pool 'minority'): the question is kept only when its first two draws are both
right on every minority line (a question with one draw is held: 'needs a second draw'); the trace is then its first
passing draw. Other questions: the first passing draw. One trace per question.
Outputs: DIR2/kept.jsonl (qid, variant, draw index, text, reasoning, think_tokens, the parsed answer, carried keys),
DIR2/verify.json (per-family counts and keep rates; reasons a draw fails, a draw can fail several).
"""
import argparse
import collections
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CON1_LIB", HERE)
import facets as F  # noqa: E402

CHECKS = ("applied", "H", "feasible", "violated", "complete", "think")


def read_reply(text, q):
    """(parsed dict, regime) of an answer text: the measurement reader's words, feasible, violated."""
    pf = F.pred_facets(text, "dir", {"metrics0": q["metrics0"]})
    reg = pf.get("regime", "unreadable")
    if not reg.startswith("applied"):
        return {"regime": reg}, reg
    return {"regime": reg, "feasible": reg == "applied-feasible", "violated": sorted(pf.get("violated") or ()),
            "dir": dict(pf.get("dir") or {})}, reg


def check(q, rep, n_tok, max_tok):
    """{check: bool} for one draw, and the parsed answer."""
    p, reg = read_reply(rep.get("text") or "", q)
    ok = {c: False for c in CHECKS}
    ok["think"] = bool((rep.get("reasoning") or "").strip()) and n_tok <= max_tok
    if not reg.startswith("applied"):
        return ok, p
    ok["applied"] = True
    w = p["dir"]
    ok["H"] = all(w.get(k) == td for k, td in q["H"].items())
    ok["feasible"] = p["feasible"] == bool(q["feasible"])
    ok["violated"] = set(p["violated"]) == set(q["violated"])
    ok["complete"] = all(w.get(k) in ("up", "down", "same") for k in q["truth"])
    return ok, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--replies", nargs="+", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-think-tokens", type=int, default=6000)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    P = {}
    for l in gzip.open(a.pool, "rt", encoding="utf-8"):
        if l.strip():
            q = json.loads(l)
            P[q["qid"]] = q
    D = collections.defaultdict(list)
    C = collections.Counter()
    for path in a.replies:
        for l in open(path, encoding="utf-8"):
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except ValueError:
                C["reply lines not JSON"] += 1
                continue
            if r.get("qid") not in P:
                C["replies whose qid is not in the pool"] += 1
                continue
            D[r["qid"]].append(r)
    os.makedirs(a.out, exist_ok=True)
    fam = collections.defaultdict(collections.Counter)
    with open(os.path.join(a.out, "kept.jsonl"), "w", encoding="utf-8") as fo:
        for qid, reps in D.items():
            q = P[qid]
            f = q["variant"]
            S = fam[f]
            S["questions with a reply"] += 1
            S["draws"] += len(reps)
            res = []
            for j, r in enumerate(reps):
                n_tok = len(tok.encode((r.get("reasoning") or "").strip(), add_special_tokens=False))
                ok, p = check(q, r, n_tok, a.max_think_tokens)
                res.append((j, r, ok, p, n_tok))
                S["draws passing"] += all(ok.values())
                for c in CHECKS:
                    S["draw fails: " + c] += not ok[c]
            keep = None
            if q["minority"]:
                S["minority questions with a reply"] += 1
                if len(res) < 2:
                    S["minority questions held: needs a second draw"] += 1
                else:
                    both = all(p.get("dir", {}).get(k) == q["H"][k] for _, _, _, p, _ in res[:2] for k in q["minority"])
                    if not both:
                        S["minority questions dropped: first two draws not both right on the minority lines"] += 1
                    else:
                        keep = next((x for x in res if all(x[2].values())), None)
            else:
                keep = next((x for x in res if all(x[2].values())), None)
            if keep is None:
                continue
            j, r, ok, p, n_tok = keep
            S["kept"] += 1
            S["kept minority questions"] += bool(q["minority"])
            S["kept hard questions"] += bool(q["hard"])
            S["kept think tokens"] += n_tok
            extra = {k: v for k, v in r.items() if k not in ("qid", "text", "reasoning")}
            fo.write(json.dumps({"qid": qid, "variant": f, "draw": j, "text": r.get("text"),
                                 "reasoning": r.get("reasoning"), "think_tokens": n_tok, "parsed": p,
                                 "reply": extra}, ensure_ascii=False) + "\n")
    out = {}
    for f in sorted(fam):
        S = fam[f]
        nq = S["questions with a reply"]
        out[f] = dict(S, keep_rate_questions=round(S["kept"] / max(1, nq), 3),
                      pass_rate_draws=round(S["draws passing"] / max(1, S["draws"]), 3),
                      mean_kept_think_tokens=round(S["kept think tokens"] / max(1, S["kept"]), 1))
        print("  %-9s questions %5d, draws %5d | kept %5d (%.3f of questions; minority %d, hard %d) | draws passing "
              "%.3f | mean think %.0f tokens" % (f, nq, S["draws"], S["kept"], out[f]["keep_rate_questions"],
                                                 S["kept minority questions"], S["kept hard questions"],
                                                 out[f]["pass_rate_draws"], out[f]["mean_kept_think_tokens"]))
        print("            fails: " + ", ".join("%s %d" % (c, S["draw fails: " + c]) for c in CHECKS)
              + " | minority held %d, dropped %d" % (
                  S["minority questions held: needs a second draw"],
                  S["minority questions dropped: first two draws not both right on the minority lines"]))
    for k in sorted(C):
        print("  %s: %d" % (k, C[k]))
    json.dump({"families": out, "counts": dict(C), "max_think_tokens": a.max_think_tokens, "replies": a.replies},
              open(os.path.join(a.out, "verify.json"), "w"), indent=1)
    print("COLDSTART_VERIFY_DONE")


if __name__ == "__main__":
    main()

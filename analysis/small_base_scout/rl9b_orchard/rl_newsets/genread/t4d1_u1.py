"""t4d1 / t4d1c: one update's sessions by draw class (pool entry class: repair, post, sheets, bare): sessions, think budget
reached, think tokens, invalid replies; first own reply (the trained one) and all own replies (reads only).
usage: t4d1_u1.py POOL_JSONL STEP_DIR"""
import glob, json, os, sys
pool = {}
for l in open(sys.argv[1]):
    o = json.loads(l)
    pool[(os.path.basename(o["log"])[:-6], int(o["upto"]))] = "repair" if o["phase"] == "repair" else o.get("cls", "?")
q = lambda v, p: (sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan"))
S = []
for f in sorted(glob.glob(os.path.join(sys.argv[2], "*.jsonl"))):
    L = [json.loads(l) for l in open(f)]
    h = L[0]; br = h.get("branch") or {}
    at = int(br.get("at_decision") or 0)
    cls = pool.get((br.get("from_episode"), at), "not in pool (learner store)")
    own = []
    for r in L:
        if r.get("type") == "decision" and int(r.get("t", 0)) >= at:
            rp = r["reply"]; o = r.get("outcome") or {}
            own.append((rp.get("think_end"), int(rp.get("think_tokens") or 0), o.get("kind"), int(rp.get("prompt_tokens") or 0),
                        float(rp.get("latency_s") or 0), int(rp.get("answer_tokens") or 0)))
    S.append((cls, os.path.basename(f).split("__")[0], own, h.get("problem_id")))
print("== %s: %d sessions, %d starts" % (sys.argv[2], len(S), len(set(s[1] for s in S))))
print("class | sessions starts problems | FIRST own reply: budget share (n), think tok mean med p90, invalid share (refused+malformed), prompt tok "
      "| ALL own replies: n, per session, budget share, think tok mean, invalid share")
for c in ["repair", "post", "sheets", "bare", "not in pool (learner store)", "ALL"]:
    X = [s for s in S if c == "ALL" or s[0] == c]
    if not X:
        continue
    F = [s[2][0] for s in X if s[2]]; A = [d for s in X for d in s[2]]
    nf, na = max(1, len(F)), max(1, len(A))
    th = [d[1] for d in F]
    bad = lambda D: sum(d[2] in ("refused", "malformed") for d in D)
    print("%-28s | %3d %3d %3d | %.3f (%d of %d), %.0f %.0f %.0f, %.3f (%d), %.0f | %d, %.2f, %.3f (%d), %.0f, %.3f" % (
        c, len(X), len(set(s[1] for s in X)), len(set(s[3] for s in X)),
        sum(d[0] == "budget" for d in F) / nf, sum(d[0] == "budget" for d in F), len(F), sum(th) / nf, q(th, .5), q(th, .9), bad(F) / nf, bad(F),
        sum(d[3] for d in F) / nf, len(A), len(A) / max(1, len(X)), sum(d[0] == "budget" for d in A) / na, sum(d[0] == "budget" for d in A),
        sum(d[1] for d in A) / na, bad(A) / na))
kinds = {}
for s in S:
    for d in s[2]:
        kinds[d[2]] = kinds.get(d[2], 0) + 1
print("outcome kinds over all own replies:", kinds)

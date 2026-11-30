"""Phase 0 (coordinator's order 11-30): can the untrained base (arm-D settings) learn from simulator results in context?
Inputs for the SIB and SHUF arms (CPU, drc; no live simulation except inventory2's common-seed checks, see below).

    python phase0_build.py --queries Q --qflags QF --lflags LF --armd D --states test_states.jsonl.gz --out DIR \\
        [--families ...] [--per-family 60] [--wrong 45] [--k 4] [--seed 0] \\
        [--inv2-code CODE --inv2-harness V3RC --problems P.jsonl --con1-lib DIR --workers 8]

Questions, per family: truth-applied questions without a question flag that have >= 1 headline line (true up/down, a
coupled metric (not facets.DIRECT), no line flag in LF: give the file with the needs_solve flags). Arm-D-wrong questions
(>= 1 headline line arm D's main answer gets wrong) first: --wrong of them at random, then all-right questions up to
--per-family (fewer when a pool runs short; reported). Random: random.Random('phase0|seed|family').
Siblings (SIB): --k moves drawn uniformly (random.Random('phase0-sib|seed|sid|qi')) from the state's stored legal moves
in test_states (src holds 'legal', a stored result), leaving out the asked move and every move on the same element:
a move's elements = its first argument (and both atoms / nodes of BREAK_BOND, ADD_RING_BOND, INSTALL_LINK, REMOVE_LINK
style two-element verbs: both integer arguments), so the same verb on the same element is out too.
SHUF: --k result messages of another state of the same family (a different problem), the state and its moves drawn with
random.Random('phase0-shuf|seed|sid|qi') from its stored legal moves.
Block (both arms), appended to the arm-D user text before the question:
  'SIMULATOR RESULTS (other moves at this state, each simulated on a copy of the current design):' + the k stored
  CHECK RESULT messages, one blank line apart.
inventory2 (stochastic): stored test_states results are scored at seed t + 1 while the printed metrics0 is at the seed
of the last applied move (the defect queries_v3_inv2cs fixed for the asked moves). Each inventory2 sibling (SIB and
SHUF) is therefore checked again at its state's printed-metrics seed through conseq_lib (inv2_common_seed.py's rebuild
and seed handling; the rebuild must reproduce metrics0, or the build stops).
Outputs in DIR: questions.jsonl (selection, headline truth, arm D's words, shown siblings with their truth),
queries_sib.jsonl and queries_shuf.jsonl (think_client input: one record per question, sid 'SID|QI', its one move).
"""
import argparse
import collections
import gzip
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HEAD = "SIMULATOR RESULTS (other moves at this state, each simulated on a copy of the current design):"
TWO_ELEM = {"BREAK_BOND", "ADD_RING_BOND", "ADD_BOND", "INSTALL_LINK", "REMOVE_LINK"}
_ENV = None


def tdir(b, a):
    return "same" if abs(a - b) <= max(1e-5 * abs(b), 1e-12) else ("up" if a > b else "down")


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def elements(move):
    m = re.match(r"\s*(\w+)\((.*)\)\s*$", move)
    if not m:
        return {move}
    verb, args = m.group(1), [x.strip() for x in re.split(r",(?![^\[]*\])", m.group(2))]
    out = {args[0]} if args else set()
    if verb in TWO_ELEM:
        out |= {x for x in args[:2] if re.fullmatch(r"\d+", x)}
    return out


def is_legal(m):
    return "legal" in str(m.get("src")) and bool(m.get("result"))


def inv2_job(args):
    """inventory2: check the given moves at the state's printed-metrics seed (inv2_common_seed.job's rebuild)."""
    code, harness, lib, st, spec, moves = args
    global _ENV
    sys.path.insert(0, lib)
    if _ENV is None:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        from conseq_lib import Env
        _ENV = Env(code, harness)
    from conseq_lib import State
    s = State(_ENV, st["variant"], spec)
    s.turn_log = []
    k_cur = 0
    for kind, mv, answer in st.get("turn_log") or []:
        if kind == "skip":
            s.turn_log.append((kind, None, None))
            s.skip_turn()
            continue
        mvo = _ENV.D.Move.from_dict(mv) if s.native else {"i": int(mv["i"]), "p": mv["p"], "v": float(mv["v"])}
        s.turn_log.append((kind, mv, answer))
        t_before = s.t
        if s.commit(mvo, answer) is None:
            k_cur = t_before + 1
    ok = all(abs(float(s.metrics[k]) - float(v)) <= 1e-12 * max(1.0, abs(float(v))) for k, v in st["metrics0"].items())
    out = {}
    for mv in moves:
        p = s.parse(mv)
        if p is None:
            out[mv] = None
            continue
        t = s.t
        s.t = k_cur - 1
        try:
            out[mv] = s.result_of(p)
        finally:
            s.t = t
    return st["sid"], ok, out


def main():
    ap = argparse.ArgumentParser()
    for x in ("queries", "qflags", "lflags", "armd", "states", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--families", nargs="+", default=["frame3d2", "seir2", "circuit2", "traffic2", "grid2", "thermal2",
                                                       "inventory2", "molopt"])
    ap.add_argument("--per-family", type=int, default=60)
    ap.add_argument("--wrong", type=int, default=45)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inv2-code")
    ap.add_argument("--inv2-harness")
    ap.add_argument("--problems")
    ap.add_argument("--con1-lib", default=HERE)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sys.path.insert(0, a.con1_lib)
    import facets as F
    Q = {}
    for l in open(a.queries, encoding="utf-8"):
        q = json.loads(l)
        if q["variant"] in a.families:
            Q[q["sid"]] = q
    qflag = {(l.split("\t")[0], int(l.split("\t")[1])) for l in open(a.qflags) if l.strip()}
    lflag = {(l.split("\t")[0], int(l.split("\t")[1]), l.split("\t")[2]) for l in open(a.lflags) if l.strip()}
    D = {}
    for l in open(a.armd, encoding="utf-8"):
        r = json.loads(l)
        if r["sid"] in Q and not str(r.get("finish", "")).startswith("error"):
            D.setdefault((r["sid"], int(r["qi"])), r)
    S, by_fam = {}, collections.defaultdict(list)
    op = gzip.open if a.states.endswith(".gz") else open
    for l in op(a.states, "rt", encoding="utf-8"):
        st = json.loads(l)
        if st["variant"] in a.families:
            S[st["sid"]] = st
            by_fam[st["variant"]].append(st["sid"])
    # the questions
    pools = collections.defaultdict(lambda: {"wrong": [], "right": []})
    for sid, q in sorted(Q.items()):
        direct = F.DIRECT.get(q["variant"], set())
        for j, m in enumerate(q["moves"]):
            if m["verdict"] == "refused" or not m.get("metrics_after") or (sid, j) in qflag or (sid, j) not in D:
                continue
            H = {}
            for k, b in q["metrics0"].items():
                av = m["metrics_after"].get(k)
                if num(av) and num(b) and k not in direct and (sid, j, k) not in lflag:
                    td = tdir(float(b), float(av))
                    if td != "same":
                        H[k] = td
            if not H:
                continue
            pf = F.pred_facets(D[(sid, j)].get("text"), "dir", q)
            w = dict(pf.get("dir") or {}) if pf["regime"].startswith("applied") else {}
            dw = {k: w.get(k, "none") for k in H}
            pools[q["variant"]]["wrong" if any(dw[k] != td for k, td in H.items()) else "right"].append(
                {"sid": sid, "qi": j, "H": H, "armd": dw})
    sel = []
    report = []
    for f in a.families:
        rng = random.Random("phase0|%d|%s" % (a.seed, f))
        pw, pr = pools[f]["wrong"], pools[f]["right"]
        tw = rng.sample(pw, min(a.wrong, len(pw)))
        tr = rng.sample(pr, min(a.per_family - len(tw), len(pr)))
        report.append("  %-10s pool wrong %4d right %4d | selected wrong %2d right %2d" % (f, len(pw), len(pr), len(tw), len(tr)))
        sel += [dict(x, family=f, criterion="dwrong") for x in tw] + [dict(x, family=f, criterion="allright") for x in tr]
    # siblings
    need_inv2 = collections.defaultdict(set)              # sid -> moves to check at the common seed
    for x in sel:
        sid, j, f = x["sid"], x["qi"], x["family"]
        q, st = Q[sid], S.get(sid)
        if st is None:
            raise SystemExit("state %s not in %s" % (sid, a.states))
        asked = q["moves"][j]["move"]
        el = elements(asked)
        cand = [m for m in st["moves"] if is_legal(m) and m["move"] != asked and not (elements(m["move"]) & el)]
        rng = random.Random("phase0-sib|%d|%s|%d" % (a.seed, sid, j))
        x["sib"] = [{"move": m["move"], "result": m["result"], "metrics_after": m.get("metrics_after"),
                     "verdict": m["verdict"]} for m in rng.sample(cand, min(a.k, len(cand)))]
        x["sib_pool"] = len(cand)
        rng2 = random.Random("phase0-shuf|%d|%s|%d" % (a.seed, sid, j))
        others = [s2 for s2 in sorted(by_fam[f]) if s2 != sid and S[s2]["problem_id"] != q["problem_id"]
                  and sum(1 for m in S[s2]["moves"] if is_legal(m)) >= a.k]
        o = S[rng2.choice(others)]
        om = [m for m in o["moves"] if is_legal(m)]
        x["shuf_sid"] = o["sid"]
        x["shuf"] = [{"move": m["move"], "result": m["result"], "metrics_after": m.get("metrics_after"),
                      "verdict": m["verdict"]} for m in rng2.sample(om, a.k)]
        if f == "inventory2":
            need_inv2[sid] |= {m["move"] for m in x["sib"]}
            need_inv2[o["sid"]] |= {m["move"] for m in x["shuf"]}
    if need_inv2:
        if not (a.inv2_code and a.inv2_harness and a.problems):
            raise SystemExit("inventory2 siblings need --inv2-code --inv2-harness --problems (common-seed checks)")
        specs = {}
        for l in open(a.problems, encoding="utf-8"):
            r = json.loads(l)
            specs[r["spec"]["problem_id"]] = r["spec"]
        jobs = [(a.inv2_code, a.inv2_harness, a.con1_lib, S[sid], specs[S[sid]["problem_id"]], sorted(mv))
                for sid, mv in sorted(need_inv2.items())]
        from multiprocessing import Pool
        res = {}
        with Pool(a.workers) as pool:
            for sid, ok, out in pool.imap_unordered(inv2_job, jobs, chunksize=1):
                if not ok:
                    raise SystemExit("inventory2 rebuild of %s does not reproduce metrics0" % sid)
                res[sid] = out
        n = 0
        for x in sel:
            if x["family"] != "inventory2":
                continue
            for key, src in (("sib", x["sid"]), ("shuf", x["shuf_sid"])):
                for m in x[key]:
                    r = res[src][m["move"]]
                    if r is None:
                        raise SystemExit("inventory2 move %s at %s did not parse" % (m["move"], src))
                    m.update(result=r["result"], metrics_after=r.get("metrics_after"), verdict=r.get("verdict"),
                             recheck="common_seed")
                    n += 1
        report.append("  inventory2: %d sibling messages checked again at the printed-metrics seed (%d states)" % (
            n, len(need_inv2)))
    # outputs
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "questions.jsonl"), "w", encoding="utf-8") as fo:
        for x in sel:
            q = Q[x["sid"]]
            for key in ("sib", "shuf"):
                m0 = q["metrics0"] if key == "sib" else S[x["shuf_sid"]]["metrics0"]
                for m in x[key]:
                    ma = m.get("metrics_after") or {}
                    m["dirs"] = {k: tdir(float(b), float(ma[k])) for k, b in m0.items()
                                 if num(b) and num(ma.get(k))} if m.get("verdict") != "refused" else {}
            fo.write(json.dumps(dict(x, qid="%s|%d" % (x["sid"], x["qi"]), group=q["group"],
                                     move=q["moves"][x["qi"]]["move"]), ensure_ascii=False) + "\n")
    for key, name in (("sib", "queries_sib.jsonl"), ("shuf", "queries_shuf.jsonl")):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as fo:
            for x in sel:
                q = Q[x["sid"]]
                block = "\n\n" + HEAD + "\n\n" + "\n\n".join(m["result"].strip() for m in x[key])
                fo.write(json.dumps({"sid": "%s|%d" % (x["sid"], x["qi"]), "variant": q["variant"], "group": q["group"],
                                     "problem_id": q["problem_id"], "system": q["system"], "user": q["user"] + block,
                                     "metrics0": q["metrics0"], "moves": [q["moves"][x["qi"]]]}, ensure_ascii=False) + "\n")
    short = [x for x in sel if len(x["sib"]) < a.k]
    print("phase0 build: %d questions -> %s" % (len(sel), a.out))
    print("\n".join(report))
    print("  questions with fewer than %d siblings after the exclusions: %d" % (a.k, len(short)))
    lens = collections.Counter(x["family"] for x in sel)
    print("  per family:", dict(lens))
    print("PHASE0_BUILD_DONE")


if __name__ == "__main__":
    main()

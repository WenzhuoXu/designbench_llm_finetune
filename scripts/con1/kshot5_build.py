"""kshot5-reader prompts (coordinator's build order 12-02; CPU on drc, no simulation: every stored legal move of every
stored state carries its simulated outcome).

    python kshot5_build.py --states kshot2/states.jsonl.gz --used FILE... --kshot3-pool kshot3/pool/pool.jsonl \\
        --kshot3-updates 31 --out DIR [--updates 90] [--seed 0]

Lines. One label-flag definition, the scorer's (line_kind): a numeric metric line is flagged when
make_solve_flags.flag_of names it (needs_solve; label: seir2 peak_day / pop_conservation_err, traffic2 max_density_err,
frame3d2 mechanism, ...), when make_line_flags.CATEGORICAL does, when it is exogenous (kshot1_build.exo_metrics, the
rule of make_line_flags.py), or when it is subthreshold (true up / down, |change| < 1e-3 |before|). Unflagged lines are
'direct' (facets.DIRECT) or 'w1' (coupled). A question's reward lines = its w1 lines; weight 1 when the true direction
is up / down ('moving'), .25 when it is 'same'.
Siblings. One sampler, phase0_build's (phase0_build.py:181): the state's stored legal moves (is_legal) minus the asked
move and every move sharing an element with it (same verb allowed); k = 4 exactly, as every measurement question
(coordinator 12-02 12:10; a question whose pool has fewer is not used).
Question ids ('sid'): 'pair:<problem>#t<t>:<s|sb>' and 'cw:<state sid>:<move>', unique in the pool (checked); the
runner keys groups and truth by them.
Half A, reversal pairs. Consecutive states s = s_t and s' = s_{t+1} = s_t + b of one scripted trajectory (b = the move
the walk committed, read from s''s turn_log: kshot4_build.trajectory_move). Every common move m is scanned: legal and
applied at both states, m != b, element-disjoint from b, the same argument-change sign at both
(kshot4_build.same_direction), >= 1 moving w1 line at each side, and >= 4 siblings for it: the phase-0 pool at s minus
b, kept when the move is legal at s' too. The pair's asked move is drawn uniformly among the eligible moves with >= 1
reversed line (a w1 line moving at both sides, up at one and down at the other, relative change >= 1e-3 at both);
a pair with none is not used. Siblings: 4 from that pool, the same moves in the same order at both sides, each with
its own side's stored result, never b. Both sides of a pair go into the same update.
Only the pairs the run can use are kept (ceil(updates * 16 / 5) + 8 per family, unused states first).
Half B, copy-wrong SIB questions. Per state, every legal applied move with >= 1 moving w1 line, in a seeded order, with
one sibling draw by the phase-0 sampler (4 siblings); a (move, siblings) is a question when, on >= 1 moving w1 line,
copy_same_type or copy_mode (phase0_score's copiers, over the shown siblings' true directions; type =
copy_type.review_type_fns('value'), as phase0_score) gives a wrong word. Order per family: questions with >= 2 moving
w1 lines first (fallback 1), then states unused by kshot3 / kshot4, then every state's first question before any
second, then states outside the kept pairs.
States. Training problems (split 'train') of the five families, never a state of kshot2's P rows or R prompts
(--exclude). States used by kshot3 (the first --kshot3-updates updates of its pool: QUOTA per family per update, in pool
order) or kshot4 (pair rows, SIB rows, R prompts; --used) come after every unused state (a pair is unused when both its
states are).
Updates. 64 prompts: 16 pairs (32 sides) and 32 copy-wrong questions. Within each half the families take turns, at most
ceil(n / 5) per family per update (4 pairs, 7 questions); the pool ends at the first update that cannot be filled so.
Prompt text: kshot4_build.user_text (consequence_user(state user) + phase0_build.HEAD + the siblings' CHECK RESULT
messages + targets.question('dir', move, True, sorted(metrics0), defined=False)), the phase-0 SIB layout.
Outputs: DIR/pool.jsonl.gz (one prompt per line, its 'update'), DIR/build.json (counts).
"""
import argparse
import collections
import gzip
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CON1_LIB", HERE)
import facets  # noqa: E402
from kshot1_build import exo_metrics, num, tdir  # noqa: E402
from make_line_flags import CATEGORICAL  # noqa: E402
from make_solve_flags import flag_of  # noqa: E402
from phase0_build import elements, is_legal  # noqa: E402

FAMILIES = ["circuit2", "frame3d2", "grid2", "seir2", "traffic2"]
W_SAME = 0.25
UD = ("up", "down")
PAIRS_PER_UPDATE, CW_PER_UPDATE = 16, 32
K_SIB = 4                   # every phase-0 measurement question shows 4 siblings (phase0_build.py --k 4)


def line_kind(st, m, k, exo):
    """'w1', 'direct', 'flag' or 'nonnum' for metric k under move m (the one definition, see the docstring)."""
    b, a = st["metrics0"].get(k), (m.get("metrics_after") or {}).get(k)
    if not (num(b) and num(a)):
        return "nonnum"
    f = st["variant"]
    if flag_of(f, k) or k in CATEGORICAL.get(f, ()) or k in exo:
        return "flag"
    if tdir(float(b), float(a)) != "same" and abs(float(a) - float(b)) < 1e-3 * abs(float(b)):
        return "flag"
    if k in facets.DIRECT.get(f, set()):
        return "direct"
    return "w1"


def applied(m):
    return m.get("verdict") != "refused" and bool(m.get("metrics_after"))


def truth(st, m, exo):
    """{metric: true direction} over the w1 lines of move m at state st."""
    return {k: tdir(float(st["metrics0"][k]), float(m["metrics_after"][k]))
            for k in sorted(st["metrics0"]) if line_kind(st, m, k, exo) == "w1"}


def rel(st, m, k):
    """|after - before| / |before| (1 when before is 0 and after differs), kshot4_build.pair_lines' rule."""
    b, a = float(st["metrics0"][k]), float(m["metrics_after"][k])
    return abs(a - b) / abs(b) if b else float(a != b)


def moving(t):
    return any(d in UD for d in t.values())


def sib_pool(st, m):
    """phase0_build.py:181."""
    el = elements(m["move"])
    return [x for x in st["moves"] if is_legal(x) and x["move"] != m["move"] and not (elements(x["move"]) & el)]


def sib_dirs(st, x):
    if x.get("verdict") == "refused":
        return {}
    ma = x.get("metrics_after") or {}
    return {k: tdir(float(b), float(ma[k])) for k, b in st["metrics0"].items() if num(b) and num(ma.get(k))}


def copy_wrong_lines(st, m, sibs, t, verb_of, sign_of, mode):
    """Moving w1 lines where copy_same_type or copy_mode (phase0_score.py:126-141) gives a wrong word."""
    typ = lambda x: (verb_of(x), sign_of(x))                     # noqa: E731
    dirs = [sib_dirs(st, x) for x in sibs]
    same_t = [i for i, x in enumerate(sibs) if typ(x) == typ(m)]
    same_v = [i for i, x in enumerate(sibs) if verb_of(x) == verb_of(m)]
    cst = dirs[(same_t or same_v or [len(sibs) - 1])[-1]]
    return [k for k, td in t.items() if td in UD and (cst.get(k, "none") != td or mode([d.get(k) for d in dirs]) != td)]


def record(st, m, sibs, t, kind, **extra):
    from kshot4_build import user_text
    return dict({"variant": st["variant"], "problem_id": st["problem_id"], "t": st["t"], "state_sid": st["sid"],
                 "kind": kind, "system": st["system"], "user": user_text(st, m["move"], sibs),
                 "metrics0": st["metrics0"], "move": m["move"], "truth": t,
                 "weight": {k: (1.0 if d in UD else W_SAME) for k, d in t.items()},
                 "siblings": [x["move"] for x in sibs]}, **extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="jsonl files whose 'sid' states are never used (kshot2 P / R)")
    ap.add_argument("--used", nargs="*", default=[], help="jsonl files whose 'sid' states come last (kshot4)")
    ap.add_argument("--kshot3-pool")
    ap.add_argument("--kshot3-updates", type=int, default=31)
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import copy_type
    import phase0_score
    from kshot4_build import same_direction, trajectory_move
    verb_of, sign_of, _ = copy_type.review_type_fns("value")
    used, excl, C = set(), set(), collections.Counter()
    for p in a.exclude:
        n0 = len(excl)
        for l in open(p, encoding="utf-8"):
            if l.strip():
                excl.add(json.loads(l)["sid"])
        C["excluded sids (kshot2) from %s" % os.path.basename(p)] = len(excl) - n0
    for p in a.used:
        n0 = len(used)
        for l in open(p, encoding="utf-8"):
            if l.strip():
                used.add(json.loads(l)["sid"])
        C["used sids from %s" % os.path.basename(os.path.dirname(os.path.dirname(p)) + "/" + os.path.basename(p))] = \
            len(used) - n0
    if a.kshot3_pool:
        from kshot3_build import QUOTA
        n0 = len(used)
        for l in open(a.kshot3_pool, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r["index"] < a.kshot3_updates * QUOTA[r["variant"]]:
                    used.add(r["sid"])
        C["used sids from kshot3's first %d updates" % a.kshot3_updates] = len(used) - n0
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for l in gzip.open(a.states, "rt", encoding="utf-8"):
        if l.strip():
            st = json.loads(l)
            if st["variant"] in FAMILIES and st.get("split") == "train":
                C[st["variant"] + " states"] += 1
                if st["sid"] in excl:
                    C[st["variant"] + " states excluded (kshot2 P / R)"] += 1
                    continue
                by[st["variant"]][st["problem_id"]][st["t"]] = st
                C[st["variant"] + " states used by kshot3 / kshot4"] += st["sid"] in used
    pairs, cws, stats = {}, {}, {}
    for f in FAMILIES:
        rng = random.Random("kshot5-pair|%d|%s" % (a.seed, f))
        cand = [(pid, t) for pid, ts in sorted(by[f].items()) for t in sorted(ts) if t + 1 in ts]
        rng.shuffle(cand)
        cand.sort(key=lambda pt: int(by[f][pt[0]][pt[1]]["sid"] in used or by[f][pt[0]][pt[1] + 1]["sid"] in used))
        out = []
        for pid, t in cand:
            s0, s1 = by[f][pid][t], by[f][pid][t + 1]
            C[f + " pairs scanned"] += 1
            b = trajectory_move(s0, s1)
            if b is None:
                C[f + " pairs: trajectory move not found"] += 1
                continue
            eb = elements(b["move"])
            at1 = {m["move"]: m for m in s1["moves"] if is_legal(m)}
            x0, x1 = exo_metrics(s0), exo_metrics(s1)
            elig = []
            for m0 in s0["moves"]:
                if not (is_legal(m0) and applied(m0)) or m0["move"] == b["move"] or elements(m0["move"]) & eb:
                    continue
                m1 = at1.get(m0["move"])
                if m1 is None or not applied(m1) or not same_direction(m0, m1):
                    continue
                t0, t1 = truth(s0, m0, x0), truth(s1, m1, x1)
                if not (moving(t0) and moving(t1)):
                    continue
                pool = [x for x in sib_pool(s0, m0) if x["move"] != b["move"] and x["move"] in at1]
                if len(pool) < K_SIB:
                    C[f + " eligible-but-siblings moves (fewer than %d legal at both sides)" % K_SIB] += 1
                    continue
                rev = [k for k in t0 if t0[k] in UD and t1.get(k) in UD and t0[k] != t1[k]
                       and rel(s0, m0, k) >= 1e-3 and rel(s1, m1, k) >= 1e-3]
                elig.append((m0, m1, pool, t0, t1, rev))
            C[f + " eligible asked moves (all pairs)"] += len(elig)
            withrev = [e for e in elig if e[5]]
            C[f + " eligible asked moves with a reversal"] += len(withrev)
            if not elig:
                C[f + " pairs without an eligible asked move"] += 1
                continue
            if not withrev:
                C[f + " pairs without a reversal among their eligible moves"] += 1
                continue
            m0, m1, pool, t0, t1, rev = withrev[rng.randrange(len(withrev))]
            sib0 = rng.sample(pool, K_SIB)
            sib1 = [at1[x["move"]] for x in sib0]                 # the same moves in the same order at s+b
            pair_id = "%s#t%d" % (pid, t)
            tier = int(s0["sid"] in used or s1["sid"] in used)
            out.append([record(st, m, sib, tt, "pair", sid="pair:%s:%s" % (pair_id, side), pair_id=pair_id, side=side,
                               b=b["move"], reversed=rev, tier=tier, n_eligible=len(elig), n_eligible_rev=len(withrev))
                        for side, st, m, sib, tt in (("s", s0, m0, sib0, t0), ("sb", s1, m1, sib1, t1))])
            C[f + " pairs found (tier %d)" % tier] += 1
        need = math.ceil(a.updates * PAIRS_PER_UPDATE / len(FAMILIES)) + 8
        pairs[f] = out[:need]                    # the pairs the run can use; their states go last in half B
        in_pair = {r["state_sid"] for pr in pairs[f] for r in pr}
        C[f + " pairs reserved"] = len(pairs[f])
        # half B: every copy-wrong (asked move, sibling draw) of a state; states' first questions before any second
        rng = random.Random("kshot5-cw|%d|%s" % (a.seed, f))
        sts = [st for pid, ts in sorted(by[f].items()) for t, st in sorted(ts.items())]
        rng.shuffle(sts)
        sts.sort(key=lambda st: (int(st["sid"] in used), int(st["sid"] in in_pair)))
        per_state = []
        for st in sts:
            exo = exo_metrics(st)
            ms = [m for m in st["moves"] if is_legal(m) and applied(m)]
            random.Random("kshot5-cw-ask|%d|%s" % (a.seed, st["sid"])).shuffle(ms)
            qs = []
            for m in ms:
                t = truth(st, m, exo)
                if not moving(t):
                    continue
                pool = sib_pool(st, m)
                if len(pool) < K_SIB:
                    continue
                rs = random.Random("kshot5-cw-sib|%d|%s|%s" % (a.seed, st["sid"], m["move"]))
                sib = rs.sample(pool, K_SIB)
                cw = copy_wrong_lines(st, m, sib, t, verb_of, sign_of, phase0_score.mode)
                if cw:                           # the prompt text is built when the question is written
                    qs.append({"st": st, "m": m, "sib": sib, "t": t, "cw": cw, "tier": int(st["sid"] in used),
                               "in_pair": st["sid"] in in_pair, "n_moving": sum(d in UD for d in t.values())})
            if not qs:
                C[f + " states without a copy-wrong question"] += 1
                continue
            qs.sort(key=lambda e: e["n_moving"] < 2)                 # >= 2 moving lines first, seeded order kept
            for i, e in enumerate(qs):
                e["q_rank"], e["s_order"] = i, len(per_state)
            C[f + " states with copy-wrong questions"] += 1
            C[f + " copy-wrong questions found"] += len(qs)
            C[f + " copy-wrong questions found with >= 2 moving lines"] += sum(e["n_moving"] >= 2 for e in qs)
            per_state.append(qs)
        # order: >= 2 moving lines (fallback 1), then states unused by kshot3 / kshot4, then every state's first
        # question before any second, then states outside the kept pairs
        out = sorted((e for qs in per_state for e in qs),
                     key=lambda e: (e["n_moving"] < 2, e["tier"], e["q_rank"], e["in_pair"], e["s_order"]))
        cws[f] = out
        stats[f] = {"pairs": len(pairs[f]), "copy_wrong": len(cws[f]),
                    "pairs_unused_states": sum(1 for p in pairs[f] if p[0]["tier"] == 0),
                    "copy_wrong_unused_states": sum(1 for r in cws[f] if r["tier"] == 0)}
        print("  %-9s pairs %4d (%d on unused states) | copy-wrong %4d (%d on unused states)" % (
            f, stats[f]["pairs"], stats[f]["pairs_unused_states"], stats[f]["copy_wrong"],
            stats[f]["copy_wrong_unused_states"]), flush=True)
    # updates: families take turns within each half, at most ceil(n / 5) per family per update
    cap_p, cap_c = math.ceil(PAIRS_PER_UPDATE / len(FAMILIES)), math.ceil(CW_PER_UPDATE / len(FAMILIES))
    qp = {f: list(pairs[f]) for f in FAMILIES}
    qc = {f: list(cws[f]) for f in FAMILIES}

    def take(q, n, cap, u):
        got, per = [], collections.Counter()
        order = FAMILIES[u % len(FAMILIES):] + FAMILIES[:u % len(FAMILIES)]
        while len(got) < n:
            moved = False
            for f in order:
                if len(got) < n and q[f] and per[f] < cap:
                    got.append(q[f].pop(0))
                    per[f] += 1
                    moved = True
            if not moved:
                return None, per
        return got, per

    os.makedirs(a.out, exist_ok=True)
    n_upd, fam_tot, seen = 0, collections.Counter(), set()
    with gzip.open(os.path.join(a.out, "pool.jsonl.gz"), "wt", encoding="utf-8") as fo:
        for u in range(1, a.updates + 1):
            snap = ({f: list(v) for f, v in qp.items()}, {f: list(v) for f, v in qc.items()})
            gp, pp = take(qp, PAIRS_PER_UPDATE, cap_p, u)
            gc, pc = take(qc, CW_PER_UPDATE, cap_c, u)
            if gp is None or gc is None:
                qp, qc = snap
                C["pool ends: update %d cannot be filled under the family caps (pairs %s, copy-wrong %s)" % (
                    u, "ok" if gp is not None else dict(pp), "ok" if gc is not None else dict(pc))] += 1
                break
            for pr in gp:
                for r in pr:
                    if r["sid"] in seen:
                        raise SystemExit("question id %s twice" % r["sid"])
                    seen.add(r["sid"])
                    fo.write(json.dumps(dict(r, update=u), ensure_ascii=False) + "\n")
                    fam_tot["%s pair sides" % r["variant"]] += 1
            for e in gc:
                st = e["st"]
                r = record(st, e["m"], e["sib"], e["t"], "cw", sid="cw:%s:%s" % (st["sid"], e["m"]["move"]),
                           copy_wrong=e["cw"], tier=e["tier"], in_pair=e["in_pair"], q_rank=e["q_rank"],
                           n_moving=e["n_moving"])
                if r["sid"] in seen:
                    raise SystemExit("question id %s twice" % r["sid"])
                seen.add(r["sid"])
                fo.write(json.dumps(dict(r, update=u), ensure_ascii=False) + "\n")
                fam_tot["%s copy-wrong" % r["variant"]] += 1
            n_upd = u
    tot = {"updates": n_upd, "prompts": 64 * n_upd, "pair_sides": 32 * n_upd, "copy_wrong": 32 * n_upd,
           "reversal_share": 0.5 if n_upd else 0.0,
           "pairs_left": sum(len(v) for v in qp.values()), "copy_wrong_left": sum(len(v) for v in qc.values())}
    print("  ALL %s" % tot)
    print("  per family in the pool: %s" % dict(sorted(fam_tot.items())))
    for k in sorted(C):
        print("  %s: %d" % (k, C[k]))
    json.dump({"families": stats, "total": tot, "in_pool": dict(fam_tot), "counts": dict(C), "seed": a.seed},
              open(os.path.join(a.out, "build.json"), "w"), indent=1)
    print("KSHOT5_BUILD_DONE")


if __name__ == "__main__":
    main()

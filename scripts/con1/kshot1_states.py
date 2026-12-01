"""kshot1 pool states, regenerated (CPU; coordinator's order 11-30, after the Orchard /project/community wipe took the
con1 training pool). Replaces the wiped pool for kshot1 stage A only; NOT the same distribution (scripted walks with
uniform moves, not pref1 episodes / transitions.py's half-best-by-Phi walks).

    python kshot1_states.py --code CODE --harness V3RC --problems train_p2_datav4.jsonl --exclude Q1 [Q2 ...] \\
        --out states.jsonl.gz [--families ...] [--per-family 220] [--k 12] [--max-walk 6] [--seed 0] [--workers 16]

Per family, problems in a seeded order (random.Random('kshot1-states|seed|family')), at most one state per problem:
  walk   n ~ uniform{0..max-walk} moves from the problem's initial design; each move a uniform draw (numpy rng seeded by
         sha1('kshot1-walk|seed|pid')) from the state's enumerated legal moves (conseq_lib.State.legal, the family's own
         verbs) that the simulator does not refuse (checked with result_of before the commit); a walk that reaches a
         feasible design stops there
  state  the served prompt (State.prompt: the same harness rendering as the con1 v3 test states), metrics0, turn_log
  moves  k siblings: the state's legal move texts shuffled (same seed), taken greedily on k different elements
         (phase0_build.elements), each checked live (State.result_of of the parsed text: the CHECK RESULT message)
A problem is skipped (and counted) when it is in --exclude (test / dev problem ids: any jsonl with problem_id or
spec.problem_id), when it is con1's dev split (transitions.split_of), for engibench heatconduction2d (metrics carry
peak_temperature), or when fewer than k elements are available. Output lines follow transitions.state_record's fields
(sid 'kshot1/<pid>#t<t>', split 'train', moves with src ['legal']). Resumable by problem; per-problem seconds logged.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_ENV = None


def seeded(*parts) -> int:
    return int(hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


def pick_moves(texts, k):
    """k move texts from an ordered (shuffled) list: first greedily on k different elements (phase0_build.elements);
    when the state has fewer elements than k (circuit2's 7 devices, small seir2 / traffic2 instances), the rest from
    moves on elements already used but with another verb; when even the (element, verb) pairs run out (circuit2 has
    10-11), the rest from further moves of a used pair (other argument values)."""
    from phase0_build import elements
    used, pairs, out = set(), set(), []
    for t in texts:
        el = elements(t)
        if el & used:
            continue
        used |= el
        pairs.add((frozenset(el), t.split("(")[0]))
        out.append(t)
        if len(out) == k:
            return out
    for t in texts:
        if t in out:
            continue
        key = (frozenset(elements(t)), t.split("(")[0])
        if key in pairs:
            continue
        pairs.add(key)
        out.append(t)
        if len(out) == k:
            return out
    for t in texts:                      # circuit2 (10-11 element / verb pairs): other values of a used pair
        if t not in out:
            out.append(t)
            if len(out) == k:
                break
    return out


def job(args):
    code, harness, variant, spec, k, max_walk, seed = args
    import numpy as np
    global _ENV
    if _ENV is None:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        from conseq_lib import Env
        _ENV = Env(code, harness)
    from conseq_lib import State
    from phase0_build import elements
    pid = spec["problem_id"]
    t0 = time.time()
    try:
        rng = np.random.default_rng(seeded("kshot1-walk", seed, pid))
        s = State(_ENV, variant, spec)
        s.turn_log = []
        if variant == "engibench" and "peak_temperature" in s.metrics:
            return pid, None, "heatconduction2d", time.time() - t0, 0
        n = int(rng.integers(0, max_walk + 1))
        sims = 0
        for _ in range(n):
            if s.cur.feasible:
                break
            legal = [s.fmt(mv) for mv in s.legal()]
            order = [legal[i] for i in rng.permutation(len(legal))]
            done = False
            for text in order:
                mv = s.parse(text)
                if mv is None:
                    continue
                r = s.result_of(mv)
                sims += 1
                if r.get("verdict") == "refused" or r.get("refused"):
                    continue
                cm = mv if s.native else {"i": int(mv.args["i"]), "p": mv.args["p"], "v": float(mv.args["v"])}
                s.turn_log.append(("move", cm.as_dict() if s.native else dict(cm), None))
                if s.commit(cm) is not None:
                    raise RuntimeError("walk move refused on commit: %s" % text)
                done = True
                break
            if not done:
                break
        system, user = s.prompt()
        legal = [s.fmt(mv) for mv in s.legal()]
        order = [legal[i] for i in rng.permutation(len(legal)) if s.parse(legal[i]) is not None]
        picked = pick_moves(order, k)
        moves = []
        for text in picked:
            res = s.result_of(s.parse(text))
            sims += 1
            res["move"] = text
            res["src"] = ["legal"]
            moves.append(res)
        if len(moves) < k:
            return pid, None, "fewer than %d moves on distinct (element, verb) (%d)" % (k, len(moves)), time.time() - t0, sims
        n_el = len(set().union(*[elements(m["move"]) for m in moves]))
        rec = {"sid": "kshot1/%s#t%d" % (pid, s.t), "key": "kshot1/%s" % pid, "variant": variant, "problem_id": pid,
               "split": "train", "t": s.t, "k": len(s.applied), "turn_log": [list(x) for x in s.turn_log],
               "system": system, "user": user, "phi0": float(s.cur.mean), "feasible0": bool(s.cur.feasible),
               "metrics0": {kk: float(v) for kk, v in s.metrics.items()}, "n_legal": len(legal), "walk": n,
               "n_elements": n_el, "moves": moves}
        return pid, rec, None, time.time() - t0, sims
    except Exception as e:                                       # noqa: BLE001
        return pid, None, "%s: %s" % (type(e).__name__, str(e)[:200]), time.time() - t0, 0


def main():
    ap = argparse.ArgumentParser()
    for x in ("code", "harness", "problems", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--exclude", nargs="+", default=[])
    ap.add_argument("--families", nargs="+", default=["circuit2", "frame3d2", "grid2", "seir2", "traffic2", "engibench"])
    ap.add_argument("--per-family", type=int, default=220)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--max-walk", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from transitions import split_of
    excl = set()
    for p in a.exclude:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                pid = r.get("problem_id") or (r.get("spec") or {}).get("problem_id")
                if pid:
                    excl.add(pid)
    probs = collections.defaultdict(list)
    for l in open(a.problems, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            spec = r.get("spec", r)
            v = r.get("variant") or spec.get("variant")
            if v in a.families:
                probs[v].append(spec)
    done = collections.Counter()
    have = set()
    if os.path.exists(a.out):
        for l in gzip.open(a.out, "rt", encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            have.add(r["problem_id"])
            done[r["variant"]] += 1
    C = collections.Counter()
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(a.workers) as pool:
        for f in a.families:
            P = sorted(probs[f], key=lambda s: s["problem_id"])
            random.Random("kshot1-states|%d|%s" % (a.seed, f)).shuffle(P)
            keep = []
            for s in P:
                pid = s["problem_id"]
                if pid in excl:
                    C[f + " excluded (test / dev)"] += 1
                elif split_of(pid) == "dev":
                    C[f + " con1 dev split"] += 1
                elif pid not in have:
                    keep.append(s)
            i = 0
            while done[f] < a.per_family and i < len(keep):
                batch = keep[i:i + 2 * a.workers]
                i += len(batch)
                res = pool.map(job, [(a.code, a.harness, f, s, a.k, a.max_walk, a.seed) for s in batch], chunksize=1)
                with gzip.open(a.out, "at", encoding="utf-8") as fo:
                    for pid, rec, why, sec, sims in res:
                        C[f + " seconds"] += sec
                        C[f + " sims"] += sims
                        if rec is None:
                            C["%s skipped: %s" % (f, why.split(":")[0])] += 1
                            continue
                        if done[f] >= a.per_family:
                            continue
                        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done[f] += 1
                print("  %-10s %3d states (%d problems tried) %.0f s" % (f, done[f], i, time.time() - t0), flush=True)
    for kk in sorted(C):
        print("  %s: %s" % (kk, round(C[kk], 1) if isinstance(C[kk], float) else C[kk]))
    print("states per family:", dict(done))
    print("KSHOT1_STATES_DONE %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()

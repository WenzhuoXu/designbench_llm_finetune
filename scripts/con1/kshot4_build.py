"""kshot4-pairs data (coordinator's build order 12-01, the repaired spec; CPU only, no simulation: every legal move of
every stored state already carries its simulated outcome).

    python kshot4_build.py --states kshot2/states.jsonl.gz --used kshot2/rows/p_rows.jsonl kshot2/rows/r_prompts.jsonl \\
        kshot3/pool/pool_used.jsonl --out DIR [--pairs-per-family 400] [--sib-per-family 400] [--r-per-family 360]

States: kshot2's scripted trajectories (transitions.py scripted: half best-by-Phi, half uniform; every legal move
simulated) on its training problems (train_p2_datav4 minus test / dev), families circuit2 frame3d2 grid2 seir2 traffic2.
States used by kshot2's P / R rows or kshot3's prompts (--used, by sid) are left out.

Pairs: consecutive states s_t and s_{t+1} = s_t + b_t of one trajectory (b = the move the walk committed, read from
s_{t+1}'s turn_log and matched to s_t's stored move). Asked move a: uniform over the moves that are legal with a stored,
applied (not refused) result at both states, share no element with b (phase0_build.elements), and change their argument
in the same direction at both (verb-surface moves: sign(v - v_old) equal; native moves: a shares no element with b, so
its target is unchanged). One a per used consecutive pair; pairs drawn uniformly over a family's consecutive pairs (a
seeded shuffle, at most one pair per (problem, t); a state may sit in two chained pairs, with different b);
no selection on reversals.
Siblings: k ~ U{2..6}, uniform over s's stored legal moves minus a and every move sharing an element with a, drawn
once at s; at s+b the same move strings, those legal there (stored with a result), in the same order.
Rows (kshot2's P layout, conseq_format.encode_answer_nothink): user = consequence_user(state user) + phase0 HEAD +
sibling CHECK RESULT messages + targets.question('dir', a, True, sorted(metrics0), defined=False); the answer in the
base's dir layout; weight 1 on the direction words of coupled unflagged lines, .01 elsewhere, 0 on flagged lines
(subthreshold < 1e-3, exogenous, label defects) (kshot2_build.answer).
Pair lines (for the trainer's pair term): weight-1 lines at both sides whose true directions differ, both up / down and
both changing by >= 1e-3 relative; each row carries them with the character span of its direction word.
SIB rows: kshot2's P construction (kshot2_build.asked_move: pick_moves(st, 8), first applied move with a weight-1
up / down line) on new states (not used above, not in a pair), one per state, spread over problems.
R prompts: kshot2's R construction on further new states, then (when a family runs out) on states a pair or SIB
row already uses, with another asked-move draw (for kshot2_rthink.py on GPU, later).
Outputs: DIR/pair_rows.jsonl, DIR/sib_rows.jsonl, DIR/r_prompts.jsonl, DIR/build.json.
"""
import argparse
import collections
import gzip
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAMILIES = ["circuit2", "frame3d2", "grid2", "seir2", "traffic2"]


def answer_spans(text, names):
    """{metric: (start, end)} of the direction word on each 'metric: dir' line of the dir answer."""
    out, pos = {}, 0
    for line in text.split("\n"):
        k, _, d = line.partition(": ")
        if k in names and d in ("up", "down", "same"):
            out[k] = (pos + len(k) + 2, pos + len(line))
        pos += len(line) + 1
    return out


def user_text(st, move, sibs):
    import targets
    from conseq_lib import consequence_user
    from phase0_build import HEAD
    u = consequence_user(st["user"])
    if "YOUR MOVE" in u or "<action>" in u:
        raise ValueError("move-request text left in %s" % st["sid"])
    u += "\n\n" + HEAD + "\n\n" + "\n\n".join(x["result"].strip() for x in sibs)
    return u + targets.question("dir", move, True, sorted(st["metrics0"]), defined=False)


def p_row(st, m, sibs, exo, C, kind, extra):
    from kshot2_build import answer
    text, spans = answer(st, m, exo, C)
    return {"messages": [{"role": "system", "content": st["system"]},
                         {"role": "user", "content": user_text(st, m["move"], sibs)},
                         {"role": "assistant", "content": text, "supervise_spans": spans, "fixed_weight": 0.01}],
            "supervise": "answer_nothink", "domain": st["variant"], "tier": "kshot4_" + kind, "sid": st["sid"],
            "instance": st["problem_id"],
            "kshot4": dict(kind=kind, move=m["move"], t=st["t"], k=len(sibs), siblings=[x["move"] for x in sibs],
                           exo=sorted(exo), **extra)}


def trajectory_move(s0, s1):
    """The stored move of s0 that the walk committed to reach s1 (the last turn_log entry of s1), or None."""
    tl0, tl1 = s0["turn_log"], s1["turn_log"]
    if len(tl1) != len(tl0) + 1 or [list(x) for x in tl1[:-1]] != [list(x) for x in tl0]:
        return None
    kind, mv, _ = tl1[-1]
    if kind != "move":
        return None
    for m in s0["moves"]:
        a = m.get("args") or {}
        if "verb" in mv and "args" in mv:                    # native: {verb, args}
            if a.get("verb") == mv["verb"] and a.get("args") == mv["args"]:
                return m
        else:                                                # verb surface: {i, p, v}
            x = a.get("args") or {}
            if x.get("i") == mv.get("i") and x.get("p") == mv.get("p") and \
                    abs(float(x.get("v", 0)) - float(mv.get("v", 0))) <= 1e-9 * max(1.0, abs(float(mv.get("v", 0)))):
                return m
    return None


def same_direction(m0, m1):
    a0, a1 = m0.get("args") or {}, m1.get("args") or {}
    if "v_old" in a0 and "v_old" in a1 and a0.get("v_old") is not None and a1.get("v_old") is not None:
        v0, v1 = float((a0.get("args") or {}).get("v")), float((a1.get("args") or {}).get("v"))
        d0, d1 = v0 - float(a0["v_old"]), v1 - float(a1["v_old"])
        return (d0 > 0) == (d1 > 0) and (d0 < 0) == (d1 < 0)
    return True                                              # native: no shared element with b, target unchanged


def pair_lines(s0, m0, x0, s1, m1, x1):
    from kshot1_build import tdir
    from kshot2_build import line_kind
    out = []
    for k in sorted(s0["metrics0"]):
        if line_kind(s0, m0, k, x0) != "w1" or line_kind(s1, m1, k, x1) != "w1":
            continue
        b0, a0 = float(s0["metrics0"][k]), float(m0["metrics_after"][k])
        b1, a1 = float(s1["metrics0"][k]), float(m1["metrics_after"][k])
        d0, d1 = tdir(b0, a0), tdir(b1, a1)
        r0 = abs(a0 - b0) / abs(b0) if b0 else float(a0 != b0)
        r1 = abs(a1 - b1) / abs(b1) if b1 else float(a1 != b1)
        if d0 in ("up", "down") and d1 in ("up", "down") and d0 != d1 and r0 >= 1e-3 and r1 >= 1e-3:
            out.append((k, d0, d1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--used", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs-per-family", type=int, default=400)
    ap.add_argument("--sib-per-family", type=int, default=400)
    ap.add_argument("--r-per-family", type=int, default=360)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from kshot1_build import exo_metrics
    from kshot2_build import asked_move
    from phase0_build import elements, is_legal
    used = set()
    for p in a.used:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                used.add(json.loads(l)["sid"])
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for l in gzip.open(a.states, "rt", encoding="utf-8"):
        if l.strip():
            st = json.loads(l)
            if st["variant"] in FAMILIES and st.get("split") == "train":
                by[st["variant"]][st["problem_id"]][st["t"]] = st
    os.makedirs(a.out, exist_ok=True)
    C = collections.Counter()
    stats = {}
    fp = open(os.path.join(a.out, "pair_rows.jsonl"), "w", encoding="utf-8")
    fs = open(os.path.join(a.out, "sib_rows.jsonl"), "w", encoding="utf-8")
    fr = open(os.path.join(a.out, "r_prompts.jsonl"), "w", encoding="utf-8")
    for f in FAMILIES:
        rng = random.Random("kshot4|%d|%s" % (a.seed, f))
        cand = [(pid, t) for pid, ts in sorted(by[f].items()) for t in sorted(ts) if t + 1 in ts
                and ts[t]["sid"] not in used and ts[t + 1]["sid"] not in used]
        rng.shuffle(cand)
        C[f + " consecutive pairs (unused states)"] = len(cand)
        in_pair, n_pairs, n_rev, n_lines = set(), 0, 0, 0
        for pid, t in cand:
            if n_pairs >= a.pairs_per_family:
                break
            s0, s1 = by[f][pid][t], by[f][pid][t + 1]
            b = trajectory_move(s0, s1)
            if b is None:
                C[f + " pair skipped: trajectory move not found"] += 1
                continue
            eb = elements(b["move"])
            at1 = {m["move"]: m for m in s1["moves"] if is_legal(m)}
            ok = [m for m in s0["moves"] if is_legal(m) and m["verdict"] != "refused" and m.get("metrics_after")
                  and m["move"] != b["move"] and not (elements(m["move"]) & eb) and m["move"] in at1
                  and at1[m["move"]]["verdict"] != "refused" and at1[m["move"]].get("metrics_after")
                  and same_direction(m, at1[m["move"]])]
            if not ok:
                C[f + " pair skipped: no asked move legal and applied at both"] += 1
                continue
            m0 = ok[rng.randrange(len(ok))]
            m1 = at1[m0["move"]]
            ea = elements(m0["move"])
            pool = [x for x in s0["moves"] if is_legal(x) and x["move"] != m0["move"] and not (elements(x["move"]) & ea)]
            k = rng.randint(2, 6)
            sib0 = rng.sample(pool, min(k, len(pool)))
            sib1 = [at1[x["move"]] for x in sib0 if x["move"] in at1]
            C[f + " siblings dropped at s+b (not legal there)"] += len(sib0) - len(sib1)
            x0, x1 = exo_metrics(s0), exo_metrics(s1)
            pl = pair_lines(s0, m0, x0, s1, m1, x1)
            pair_id = "%s|%d" % (pid, t)
            rows = []
            for side, st, m, sib, xo in (("s", s0, m0, sib0, x0), ("sb", s1, m1, sib1, x1)):
                r = p_row(st, m, sib, xo, C, "pair", {"pair_id": pair_id, "side": side, "b": b["move"]})
                spans = answer_spans(r["messages"][2]["content"], set(st["metrics0"]))
                r["kshot4"]["pair_lines"] = [{"metric": kk, "span": list(spans[kk]),
                                              "true": (d0 if side == "s" else d1), "other": (d1 if side == "s" else d0)}
                                             for kk, d0, d1 in pl]
                rows.append(r)
            for r in rows:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
            in_pair |= {s0["sid"], s1["sid"]}
            n_pairs += 1
            n_rev += bool(pl)
            n_lines += len(pl)
        # SIB rows and R prompts: new states, one per state, problems interleaved
        rest = collections.defaultdict(list)
        for pid, ts in sorted(by[f].items()):
            for t, st in sorted(ts.items()):
                if st["sid"] not in used and st["sid"] not in in_pair:
                    rest[pid].append(st)
        queues = [rest[pid] for pid in sorted(rest)]
        rng.shuffle(queues)
        for q in queues:
            rng.shuffle(q)
        order = []
        while any(queues):
            for q in queues:
                if q:
                    order.append(q.pop())
        n_sib = n_r = 0
        # R prompts may fall back to states a pair or SIB row already uses (another asked-move draw) when new ones run out
        back = [st for pid, ts in sorted(by[f].items()) for t, st in sorted(ts.items()) if st["sid"] not in used]
        rng.shuffle(back)
        order = order + [dict(st, _reuse=True) for st in back]
        for st in order:
            if n_sib >= a.sib_per_family and n_r >= a.r_per_family:
                break
            reuse = bool(st.get("_reuse"))               # SIB rows only on new states; a reused state can only be an R prompt
            if reuse and n_r >= a.r_per_family:
                continue
            exo = exo_metrics(st)
            m = asked_move(st, random.Random("kshot4-%s|%d|%s" % ("rask" if st.get("_reuse") else "ask", a.seed, st["sid"])),
                           exo)
            if m is None:
                C[f + " new state without an eligible asked move"] += 1
                continue
            ea = elements(m["move"])
            pool = [x for x in st["moves"] if is_legal(x) and x["move"] != m["move"] and not (elements(x["move"]) & ea)]
            rs = random.Random("kshot4-sib|%d|%s" % (a.seed, st["sid"]))
            sib = rs.sample(pool, min(rs.randint(2, 6), len(pool)))
            if n_sib < a.sib_per_family and not reuse:
                fs.write(json.dumps(p_row(st, m, sib, exo, C, "sib", {}), ensure_ascii=False) + "\n")
                n_sib += 1
            else:
                fr.write(json.dumps({"sid": st["sid"], "variant": f, "problem_id": st["problem_id"], "system": st["system"],
                                     "user": user_text(st, m["move"], sib), "metrics0": st["metrics0"], "move": m["move"],
                                     "t": st["t"], "k": len(sib)}, ensure_ascii=False) + "\n")
                n_r += 1
                C[f + " R prompts on reused states"] += bool(st.get("_reuse"))
        stats[f] = {"pairs": n_pairs, "pair_questions": 2 * n_pairs, "pairs_with_reversal": n_rev,
                    "reversal_share": n_rev / max(1, n_pairs), "pair_lines": n_lines, "sib_rows": n_sib, "r_prompts": n_r}
        print("  %-9s pairs %d (%.3f with >= 1 reversed line, %d reversed lines) | SIB %d | R prompts %d" % (
            f, n_pairs, n_rev / max(1, n_pairs), n_lines, n_sib, n_r), flush=True)
    for x in (fp, fs, fr):
        x.close()
    tot = {k: sum(v[k] for v in stats.values()) for k in ("pairs", "pair_questions", "pairs_with_reversal",
                                                            "pair_lines", "sib_rows", "r_prompts")}
    tot["reversal_share"] = tot["pairs_with_reversal"] / max(1, tot["pairs"])
    print("  ALL       %s" % tot)
    for k in sorted(C):
        print("  %s: %d" % (k, C[k]))
    json.dump({"families": stats, "total": tot, "counts": dict(C), "seed": a.seed}, open(os.path.join(a.out, "build.json"), "w"),
              indent=1)
    print("KSHOT4_BUILD_DONE")


if __name__ == "__main__":
    main()

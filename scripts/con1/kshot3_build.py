"""kshot3 prompt pool (coordinator's build order 12-01, stage-2 RL from the kshot2 adapter; CPU).

    python kshot3_build.py --states kshot2/states.jsonl.gz --p-rows kshot2/rows/p_rows.jsonl \\
        --r-prompts kshot2/rows/r_prompts.jsonl --out DIR [--seed 0]
    python kshot3_build.py --select DIR/pool.jsonl --update U --out UPDATE_DIR/prompts.jsonl

Pool: the kshot2 states (transitions.py scripted, five trained families) that no kshot2 P or R row used. Per state:
  asked move  the first move of build_rows.pick_moves(st, 8, rng) that is applied and has >= 1 weight-1 up/down line
              (kshot2_build.asked_move); the question is kept only with >= 2 weight-1 lines (kshot2_build.line_kind
              'w1': a coupled metric outside facets.DIRECT, numeric, unflagged = not subthreshold / exogenous / a label
              defect; any true direction, 'same' = |rel| < 1e-5)
  siblings    k = 4, drawn uniformly from the state's simulated moves (every stored move with a result: legal and
              off-grid / off-menu) whose verb differs from the asked move's verb (a state with fewer is skipped)
  user text   phase-0 SIB form: consequence_user(state user) + '\\n\\n' + HEAD + '\\n\\n' + the 4 CHECK RESULT messages +
              targets.question('dir', move, True, sorted(metrics0), defined=False)
  truth       per weight-1 line, the true word (tdir: up / down / same)
Order per family: problems in a seeded shuffle, their states in a seeded shuffle, dealt round-robin over problems (one
state per problem before any problem's second). --select takes update U's prompts: per family QUOTA[f] at offset
(U - 1) * QUOTA[f] (traffic2 11, frame3d2 10, seir2 6, grid2 3, circuit2 2 = 32).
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

QUOTA = {"traffic2": 11, "frame3d2": 10, "seir2": 6, "grid2": 3, "circuit2": 2}
K_SIB = 4


def verb(move):
    return move.split("(", 1)[0].strip()


def build(a):
    import targets
    from conseq_lib import consequence_user
    from kshot1_build import exo_metrics, tdir
    from kshot2_build import asked_move, line_kind
    from phase0_build import HEAD
    used = {json.loads(l)["sid"] for l in open(a.p_rows, encoding="utf-8") if l.strip()}
    used |= {json.loads(l)["sid"] for l in open(a.r_prompts, encoding="utf-8") if l.strip()}
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    C = collections.Counter()
    for l in gzip.open(a.states, "rt", encoding="utf-8"):
        if not l.strip():
            continue
        st = json.loads(l)
        if st["variant"] not in QUOTA or st.get("split") != "train":
            continue
        C[st["variant"] + " states"] += 1
        if st["sid"] in used:
            C[st["variant"] + " used by kshot2 P / R"] += 1
            continue
        by[st["variant"]][st["problem_id"]].append(st)
    os.makedirs(a.out, exist_ok=True)
    n_out = collections.Counter()
    with open(os.path.join(a.out, "pool.jsonl"), "w", encoding="utf-8") as fo:
        for f in sorted(QUOTA):
            probs = sorted(by[f])
            random.Random("kshot3-probs|%d|%s" % (a.seed, f)).shuffle(probs)
            queues = []
            for pid in probs:
                sts = sorted(by[f][pid], key=lambda s: s["sid"])
                random.Random("kshot3-states|%d|%s" % (a.seed, pid)).shuffle(sts)
                queues.append(sts)
            rows, rnd = [], 0
            while any(queues):
                for q in queues:
                    if not q:
                        continue
                    st = q.pop(0)
                    exo = exo_metrics(st)
                    m = asked_move(st, random.Random("kshot3-ask|%d|%s" % (a.seed, st["sid"])), exo)
                    if m is None:
                        C[f + " no eligible asked move"] += 1
                        continue
                    w1 = [k for k in sorted(st["metrics0"]) if line_kind(st, m, k, exo) == "w1"]
                    if len(w1) < 2:
                        C[f + " fewer than 2 weight-1 lines"] += 1
                        continue
                    pool = [x for x in st["moves"] if x.get("result") and x["move"] != m["move"]
                            and verb(x["move"]) != verb(m["move"])]
                    if len(pool) < K_SIB:
                        C[f + " fewer than 4 other-verb siblings"] += 1
                        continue
                    sib = random.Random("kshot3-sib|%d|%s" % (a.seed, st["sid"])).sample(pool, K_SIB)
                    user = consequence_user(st["user"])
                    if "YOUR MOVE" in user or "<action>" in user:
                        raise ValueError("move-request text left in %s" % st["sid"])
                    user += "\n\n" + HEAD + "\n\n" + "\n\n".join(x["result"].strip() for x in sib)
                    user += targets.question("dir", m["move"], True, sorted(st["metrics0"]), defined=False)
                    truth = {k: tdir(float(st["metrics0"][k]), float(m["metrics_after"][k])) for k in w1}
                    rows.append({"sid": st["sid"], "variant": f, "problem_id": st["problem_id"], "t": st["t"],
                                 "system": st["system"], "user": user, "metrics0": st["metrics0"], "move": m["move"],
                                 "move_src": m["src"], "truth": truth, "siblings": [x["move"] for x in sib],
                                 "sibling_src": ["/".join(x["src"]) for x in sib], "round": rnd})
                rnd += 1
            for i, r in enumerate(rows):
                r["index"] = i
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_out[f] = len(rows)
            w = collections.Counter(v for r in rows for v in r["truth"].values())
            print("  %-9s pool %4d prompts from %d problems (enough for %d updates at %d / update) | weight-1 lines %s" % (
                f, len(rows), len(probs), len(rows) // QUOTA[f], QUOTA[f], dict(w)), flush=True)
    for k in sorted(C):
        print("  %s: %d" % (k, C[k]))
    json.dump({"pool": dict(n_out), "counts": dict(C), "quota": QUOTA, "seed": a.seed},
              open(os.path.join(a.out, "pool.json"), "w"), indent=1)
    print("KSHOT3_POOL_DONE")


def select(a):
    by = collections.defaultdict(list)
    for l in open(a.select, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            by[r["variant"]].append(r)
    out = []
    for f, q in QUOTA.items():
        lo = (a.update - 1) * q
        take = by[f][lo:lo + q]
        if len(take) < q:
            raise SystemExit("pool exhausted for %s at update %d" % (f, a.update))
        out += take
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("update %d: %d prompts %s" % (a.update, len(out), dict(collections.Counter(r["variant"] for r in out))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states")
    ap.add_argument("--p-rows")
    ap.add_argument("--r-prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select")
    ap.add_argument("--update", type=int)
    a = ap.parse_args()
    select(a) if a.select else build(a)


if __name__ == "__main__":
    main()

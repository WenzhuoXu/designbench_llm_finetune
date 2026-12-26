"""cs4_plan.py OUT CHAINPOOL (plain python, stored files): the visits of cs4's fresh 9B collection (STAGE16_CS4_RESOLUTION.md, "Cold-start corpus").

Budget 18 x 64 x 8 sessions = 1,152 groups of eight, the same number of groups for each of the 8 cells (144); T4 and T1pub cells alternate
ordinary starts and stored 27B / Flash chain states. Training problems are drawn before states: every pass over a cell's problems is a new
random order, one state per problem and pass, no state twice.
  ordinary starts  pool_pkb1 (T1pub, T3, T4), fixed_27b, fixed_new (design0 of the new T4 boards), mfr1's T2pub anchor pool, pool_t1s
  chain states     CHAINPOOL/pool.jsonl: (state, k) with its stored return (bar) under the cell's installed valuer; k = one of the state's horizons
Window (counted calls): the cell's last installed one: T4 4 / 4, T1pub improve 4, repair 6, T3 improve 4 (mfr1), repair 2 (fcr1), T2pub 1 (the
anchors), T1s 6; at a chain state its own horizon k.
Writer: imp1g17 on T1pub and T1s (circuits), fcr1g17 on T4, T3, T2pub.
Every start must be a training problem that the held-out files do not hold.
"""
import collections
import json
import os
import random
import sys

R9 = "/project/community/wxu2/dopt_b1_9b"
H = {"T4|improve": 4, "T4|repair": 4, "T1pub|improve": 4, "T1pub|repair": 6, "T3|improve": 4, "T3|repair": 2, "T2pub|improve": 1, "T1s|repair": 6}
GROUPS = 18 * 64 // len(H)
WRITER = {"T1pub": "imp1g17", "T1s": "imp1g17", "T4": "fcr1g17", "T3": "fcr1g17", "T2pub": "fcr1g17"}


def read(p):
    root = os.path.dirname(os.path.abspath(p))
    for l in open(p, encoding="utf-8"):
        e = json.loads(l)
        if not os.path.isabs(e["log"]):
            e["log"] = os.path.join(root, e["log"])
        yield e


def main():
    out, cp = sys.argv[1:3]
    held = set()
    for f in ("T1pub", "T4", "T3"):
        held |= {json.loads(l)["problem_id"] for l in open(f"{R9}/rs1_prep/heldout/{f}.jsonl")}
    held |= {json.loads(l)["problem_id"] for l in open(f"{R9}/lab27/step5/data/T2pub_v1_heldout_lab.jsonl")}
    st = collections.defaultdict(lambda: collections.defaultdict(dict))            # (cell, kind) -> problem -> state -> visit
    for p in (f"{R9}/pool_pkb1/pool.jsonl", cp + "/fixed_27b.jsonl", cp + "/fixed_new.jsonl", f"{R9}/mfr1_prep/anchor_t2pub/pool.jsonl", f"{R9}/pool_t1s/pool.jsonl"):
        for e in read(p):
            c = f"{e['family_id']}|{e['phase']}"
            if c not in H or e.get("split", "train") != "train" or e.get("source") == "learner":
                continue
            assert e["problem_id"] not in held, e["problem_id"]
            st[(c, "ordinary")][e["problem_id"]].setdefault(e["prefix_id"], dict(state=e["prefix_id"], log=e["log"], upto=int(e["upto"]), s_P=e.get("s_P"),
                                                                                window=max(1, min(H[c], int(e["remaining"]))), src=os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p)))
    for e in read(cp + "/pool.jsonl"):
        assert e["problem_id"] not in held, e["problem_id"]
        bar = {}
        for t in e["targets"]:
            bar[int(t["k"])] = max(float(t["G"]), bar.get(int(t["k"]), 0.0))
        st[(e["cell"], "chain")][e["problem_id"]][e["prefix_id"]] = dict(state=e["prefix_id"], log=e["log"], upto=int(e["upto"]), s_P=None, bars=bar, src="chain")
    rng = random.Random(0)
    n = collections.Counter()
    with open(out + ".tmp", "w") as f:
        for (c, kind), P in sorted(st.items()):
            left = {p: rng.sample(sorted(d), len(d)) for p, d in sorted(P.items())}
            i = 0
            while left and i < GROUPS:
                for p in rng.sample(sorted(left), len(left)):
                    v = dict(P[p][left[p].pop()], cell=c, kind=kind, problem_id=p, order=i, writer=WRITER[c.split("|")[0]])
                    if kind == "chain":
                        k = rng.choice(sorted(v["bars"]))
                        v["window"], v["bar"] = k, v.pop("bars")[k]
                    v["vid"] = f"{c.replace('|', '_')}_{'c' if kind == 'chain' else 'o'}{i:04d}"
                    f.write(json.dumps(v) + "\n")
                    n[f"{c} {kind}"] += 1
                    i += 1
                    if not left[p]:
                        del left[p]
                    if i >= GROUPS:
                        break
    os.replace(out + ".tmp", out)
    print("groups a cell", GROUPS, json.dumps(n, indent=1))
    for (c, kind), P in sorted(st.items()):
        print(c, kind, "problems", len(P), "states", sum(map(len, P.values())))


main()

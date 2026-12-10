"""lab27 step 1 (coordinator 12-10 10:25): the start states.

Feasible states of cs3 on training problems in T3 and T4: pool_r3h_9b entries with source "base" (the prefixes of cs3's
own seed-0 episodes on the 200 v4 train problems, pool_v1_9b/episodes/*__cs3_qwen35_9b_merged__s0.jsonl), phase
"improve" (feasible incumbent) and at least 6 calls left. One state per (episode, calls); per problem PER_PROB states
spread over calls remaining (evenly spaced positions in the problem's states sorted by calls remaining). hzn1 starts
of these cells (pool prefixes, cs3 sibling paths stored) replace the nearest pick of their problem, so their stored
paths serve as cs3 samples. hzn2 starts are Flash-teacher states, not cs3 states, and are not used.

Order: round r takes the r-th pick of every problem (picks shuffled within a problem, seed 0), rounds in sequence and
problems shuffled within a round, T3 and T4 interleaved. Any prefix of the order is spread over problems and calls left.

  python3 lab27_draw.py POOL_DIR HZN1_DIR OUT_JSONL [PER_PROB]
"""
import collections
import json
import os
import random
import sys

pool, hzn1, out = sys.argv[1], sys.argv[2], sys.argv[3]
per = int(sys.argv[4]) if len(sys.argv) > 4 else 8
FAMS = ("T3", "T4")
MIN_LEFT = 6

by_prob = collections.defaultdict(dict)
for line in open(os.path.join(pool, "pool.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    if e["source"] != "base" or e["family_id"] not in FAMS or e["phase"] != "improve" or e["remaining"] < MIN_LEFT:
        continue
    by_prob[(e["family_id"], e["problem_id"])].setdefault((e["log"], e["calls"]), e)   # first entry per call count

# hzn1 starts in these cells, with their stored sibling paths (A + B m0 per sibling)
hz = {}
for line in open(os.path.join(hzn1, "starts_hzn1.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    if e["source"] != "base" or e["family_id"] not in FAMS or e["phase"] != "improve" or e["remaining"] < MIN_LEFT:
        continue
    s = int(e["s"])
    paths = []
    for i in range(4):
        b = os.path.join(hzn1, "run", "B", f"s{s:03d}_i{i}_m0.jsonl")
        bm = os.path.join(hzn1, "run", "B", f"s{s:03d}_i{i}_m0.meta")
        am = os.path.join(hzn1, "run", "A", f"s{s:03d}_i{i}.meta")
        try:
            ma, mb = json.load(open(am)), json.load(open(bm))
        except (OSError, ValueError):
            continue
        if ma.get("end") and mb.get("end") and os.path.exists(b):
            paths.append({"log": b, "i": i, "a_calls": ma.get("calls_made"), "b_calls": mb.get("calls_made")})
    hz[(e["log"], e["calls"])] = {"s": s, "paths": paths}

rng = random.Random(0)
picks = {}
for key, d in sorted(by_prob.items()):
    L = sorted(d.values(), key=lambda e: (-e["remaining"], e["upto"]))
    n = len(L)
    idx = sorted({min(n - 1, int((j + 0.5) * n / per)) for j in range(min(per, n))})
    chosen = [L[i] for i in idx]
    for k, h in hz.items():                                  # hzn1 starts of this problem replace the nearest pick
        if k in d and len(h["paths"]) >= 3 and all((x["log"], x["calls"]) != k for x in chosen):
            e = d[k]
            j = min(range(len(chosen)), key=lambda t: (abs(chosen[t]["remaining"] - e["remaining"]),
                                                      (chosen[t]["log"], chosen[t]["calls"]) in hz))
            if (chosen[j]["log"], chosen[j]["calls"]) not in hz:
                chosen[j] = e
    rng.shuffle(chosen)
    picks[key] = chosen

rounds = collections.defaultdict(list)
for key in sorted(picks):
    for r, e in enumerate(picks[key]):
        rounds[r].append((key, e))
rows = []
for r in sorted(rounds):
    t3 = [x for x in rounds[r] if x[0][0] == "T3"]
    t4 = [x for x in rounds[r] if x[0][0] == "T4"]
    rng.shuffle(t3)
    rng.shuffle(t4)
    seq = []
    for a, b in zip(t3, t4):
        seq += [a, b]
    seq += t3[len(t4):] + t4[len(t3):]
    for key, e in seq:
        h = hz.get((e["log"], e["calls"]))
        row = {k: e[k] for k in ("prefix_id", "family", "family_id", "problem_id", "group_id", "log", "upto",
                                  "calls", "remaining", "phase", "stratum", "s_P", "k_used", "prompt_len")}
        row.update({"order": len(rows), "round": r, "sid": f"{e['family_id']}_{len(rows):04d}",
                    "hzn1": h if (h and len(h["paths"]) >= 3) else None})
        rows.append(row)

tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as f:
    for row in rows:
        f.write(json.dumps(row, sort_keys=True) + "\n")
os.replace(tmp, out)
summ = {"states": len(rows), "per_family": dict(collections.Counter(r["family_id"] for r in rows)),
        "problems": dict(collections.Counter(r["family_id"] for r in {(x["family_id"], x["problem_id"]): x
                                                                     for x in rows}.values())),
        "hzn1_states": sum(1 for r in rows if r["hzn1"]),
        "calls_left_bins": {f: dict(sorted(collections.Counter(min(r["remaining"] // 5 * 5, 35) for r in rows
                                                               if r["family_id"] == f).items())) for f in FAMS},
        "eligible": {f: sum(len(d) for k, d in by_prob.items() if k[0] == f) for f in FAMS}}
print(json.dumps(summ, indent=1))

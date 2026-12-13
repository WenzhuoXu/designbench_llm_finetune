"""T1pub collection (coordinator 12-13 09:4x): lab27_draw_r5.py (md5 ec8bbfba, round 5's draw) with one change: pool
entries of both phases are eligible (repair-phase and improve-phase prefixes alike, no per-phase quota; the shares are
what the pool holds), so circuits whose episodes never held a feasible design get states too. Everything else as round 5:
source "base", >= 6 calls left, one state per (episode, calls), PER_PROB per problem spread over calls left, the same
generator and order, the first MAX_STATES rows. Round 5's docstring follows.

lab27 round 5 (coordinator 12-13 06:08): lab27_draw_r4.py (md5 45d078c5) with one change: the per-round order kept
only rows of family "T3" or "T4" (seq was built from t3 and t4), so a T2pub draw returned 0 states although 3,398
entries were eligible. Rows of any other family now follow, shuffled with the same generator; with only T3/T4 in
FAMS nothing else changes (shuffling an empty list draws no random number), so the T4 draw is reproduced as is.

lab27 round 4 (coordinator 12-12 19:0x): lab27_draw_r3.py (md5 97c5fd49) with three changes. (1) HZN1_DIR "none" =
no hzn1 starts (the step-3 model has no stored sibling paths; round 3 had none either). (2) Argument 9 MAX_STATES: the
states file keeps the first MAX_STATES rows of the order (370 = round 3's count; the order is spread over problems and
calls left, so the cut removes picks of the last pick round). (3) Argument 10 LOG_RE: every eligible pool entry's log
must match it (the seed-1/2 episodes of the step-3 model); the script aborts otherwise. The pool here is r4work/pool
(the step-3 model's own episodes), so "cs3" below reads "the 9B start model" and the exclusion file is empty.

lab27 round 3 (fallback, coordinator 12-12): lab27_draw_r2.py (md5 7674dda7) with one change: the families come from
argument 8 (comma list; T4 only for round 3, since the step-2 rows come from T4 states only). Round 2's docstring follows.

lab27 round 2 (coordinator 12-11 17:10): a second set of start states under round 1's rule, disjoint from round 1.

lab27_draw.py (md5 f634d961) with two additions only: (1) the (episode log, calls) keys of the round-1 states file are
removed from the eligible set before picking; (2) order, sid and round continue after round 1 (order and sid numbers
from ORDER_OFFSET, round from ROUND_OFFSET), so sids stay unique across rounds. The rule itself is unchanged:
Feasible states of cs3 on training problems in T3 and T4: pool_r3h_9b entries with source "base" (the prefixes of cs3's
own seed-0 episodes on the v4 train problems), phase "improve" (feasible incumbent) and at least 6 calls left. One state
per (episode, calls); per problem PER_PROB states spread over calls remaining (evenly spaced positions in the problem's
remaining states sorted by calls remaining). hzn1 starts of these cells not used in round 1 (pool prefixes, cs3 sibling
paths stored) replace the nearest pick of their problem. Order: round r takes the r-th pick of every problem (picks
shuffled within a problem, seed 0), rounds in sequence and problems shuffled within a round, T3 and T4 interleaved.

  python3 lab27_draw_r3.py POOL_DIR HZN1_DIR OUT_JSONL PER_PROB EXCLUDE_STATES_JSONL ORDER_OFFSET ROUND_OFFSET FAMS
"""
import collections
import json
import os
import random
import re
import sys

pool, hzn1, out = sys.argv[1], sys.argv[2], sys.argv[3]
per = int(sys.argv[4])
excl_path, OFF, ROFF = sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
FAMS = tuple(sys.argv[8].split(","))
MAX_STATES = int(sys.argv[9])
LOG_RE = re.compile(sys.argv[10])
MIN_LEFT = 6

excl = set()
for line in open(excl_path, encoding="utf-8"):
    if line.strip():
        e = json.loads(line)
        excl.add((e["log"], e["calls"]))

by_prob = collections.defaultdict(dict)
n_excl = 0
for line in open(os.path.join(pool, "pool.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    if e["source"] != "base" or e["family_id"] not in FAMS or e["remaining"] < MIN_LEFT:
        continue
    if (e["log"], e["calls"]) in excl:
        n_excl += 1
        continue
    if not LOG_RE.search(e["log"]):
        raise SystemExit(f"ABORT: eligible entry with log {e['log']} does not match {LOG_RE.pattern}")
    by_prob[(e["family_id"], e["problem_id"])].setdefault((e["log"], e["calls"]), e)   # first entry per call count

# hzn1 starts in these cells, with their stored sibling paths (A + B m0 per sibling)
hz = {}
for line in (open(os.path.join(hzn1, "starts_hzn1.jsonl"), encoding="utf-8") if hzn1 != "none" else []):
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
short = {}
for key, d in sorted(by_prob.items()):
    L = sorted(d.values(), key=lambda e: (-e["remaining"], e["upto"]))
    n = len(L)
    idx = sorted({min(n - 1, int((j + 0.5) * n / per)) for j in range(min(per, n))})
    chosen = [L[i] for i in idx]
    if len(chosen) < per:
        short[f"{key[0]}/{key[1]}"] = len(chosen)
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
    ot = [x for x in rounds[r] if x[0][0] not in ("T3", "T4")]
    rng.shuffle(t3)
    rng.shuffle(t4)
    rng.shuffle(ot)
    seq = []
    for a, b in zip(t3, t4):
        seq += [a, b]
    seq += t3[len(t4):] + t4[len(t3):] + ot
    for key, e in seq:
        h = hz.get((e["log"], e["calls"]))
        row = {k: e[k] for k in ("prefix_id", "family", "family_id", "problem_id", "group_id", "log", "upto",
                                  "calls", "remaining", "phase", "stratum", "s_P", "k_used", "prompt_len")}
        o = OFF + len(rows)
        row.update({"order": o, "round": ROFF + r, "sid": f"{e['family_id']}_{o:04d}",
                    "hzn1": h if (h and len(h["paths"]) >= 3) else None})
        rows.append(row)

n_before_cut = len(rows)
rows = rows[:MAX_STATES]
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as f:
    for row in rows:
        f.write(json.dumps(row, sort_keys=True) + "\n")
os.replace(tmp, out)
summ = {"states": len(rows), "states_before_cut": n_before_cut, "max_states": MAX_STATES,
        "pick_rounds_in_file": sorted({r["round"] for r in rows}), "per_family": dict(collections.Counter(r["family_id"] for r in rows)),
        "problems": dict(collections.Counter(r["family_id"] for r in {(x["family_id"], x["problem_id"]): x
                                                                     for x in rows}.values())),
        "hzn1_states": sum(1 for r in rows if r["hzn1"]),
        "per_phase": dict(collections.Counter(r["phase"] for r in rows)),
        "per_problem_phase": {k: dict(collections.Counter(r["phase"] for r in rows if r["problem_id"] == k)) for k in sorted({r["problem_id"] for r in rows})},
        "calls_left_bins": {f: dict(sorted(collections.Counter(min(r["remaining"] // 5 * 5, 35) for r in rows
                                                               if r["family_id"] == f).items())) for f in FAMS},
        "eligible_after_exclusion": {f: sum(len(d) for k, d in by_prob.items() if k[0] == f) for f in FAMS},
        "excluded_pool_entries": n_excl, "excluded_keys": len(excl),
        "problems_short_of_per": short,
        "overlap_with_round1": sum(1 for r in rows if (r["log"], r["calls"]) in excl)}
print(json.dumps(summ, indent=1))

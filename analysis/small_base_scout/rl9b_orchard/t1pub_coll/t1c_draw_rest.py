"""T1pub collection, drc after its 82 states (coordinator 12-13 17:5x: "when its 82 states are done, keep GPU 4 on T1pub by
continuing down the draw order of the pool prefixes not drawn (same client, same scoring, same row rule); those rows are
for the round after step 6"). The eligible set of lab27_draw_t1c.py (pool2 entries with source "base", family T1pub,
>= 6 calls left, render-check exclusions removed, the first entry per (episode, calls), every log matching LOG_RE) minus
the (episode, calls) keys of the 375 drawn states (states_t1pub_v3.jsonl); every remaining entry is taken (no per-problem
cap, so no spacing over calls left). Order as the draw: round r takes the r-th pick of every problem (picks shuffled within
a problem, generator random.Random(0)), problems shuffled within a round; order, sid and round continue from ORDER_OFFSET
and ROUND_OFFSET (sids T1pub_<order>); hzn1 None.
  python3 t1c_draw_rest.py POOL_DIR STATES_V3 EXCLUDE_JSONL OUT_JSONL ORDER_OFFSET ROUND_OFFSET LOG_RE
"""
import collections
import json
import os
import random
import re
import sys

pool, v3, excl_path, out = sys.argv[1:5]
OFF, ROFF = int(sys.argv[5]), int(sys.argv[6])
LOG_RE = re.compile(sys.argv[7])
FAMS = ("T1pub",)
MIN_LEFT = 6
key = lambda e: (os.path.basename(e["log"]), int(e["calls"]))

V = [json.loads(l) for l in open(v3, encoding="utf-8") if l.strip()]
drawn = {key(e) for e in V}
excl = {key(json.loads(l)) for l in open(excl_path, encoding="utf-8") if l.strip()}
by_prob = collections.defaultdict(dict)
n_excl, drawn_seen, n_pool = 0, set(), 0
for line in open(os.path.join(pool, "pool.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    n_pool += 1
    if e["source"] != "base" or e["family_id"] not in FAMS or e["remaining"] < MIN_LEFT:
        continue
    if key(e) in excl:
        n_excl += 1
        continue
    if not LOG_RE.search(e["log"]):
        raise SystemExit(f"ABORT: eligible entry with log {e['log']} does not match {LOG_RE.pattern}")
    if key(e) in drawn:
        drawn_seen.add(key(e))
        continue
    by_prob[(e["family_id"], e["problem_id"])].setdefault((e["log"], e["calls"]), e)

rng = random.Random(0)
picks = {}
for k, d in sorted(by_prob.items()):
    L = sorted(d.values(), key=lambda e: (-e["remaining"], e["upto"]))
    rng.shuffle(L)
    picks[k] = L
rounds = collections.defaultdict(list)
for k in sorted(picks):
    for r, e in enumerate(picks[k]):
        rounds[r].append((k, e))
rows = []
for r in sorted(rounds):
    seq = list(rounds[r])
    rng.shuffle(seq)
    for k, e in seq:
        row = {f: e[f] for f in ("prefix_id", "family", "family_id", "problem_id", "group_id", "log", "upto",
                                 "calls", "remaining", "phase", "stratum", "s_P", "k_used", "prompt_len")}
        o = OFF + len(rows)
        row.update({"order": o, "round": ROFF + r, "sid": f"{e['family_id']}_{o:04d}", "hzn1": None})
        rows.append(row)
assert not ({r["sid"] for r in rows} & {e["sid"] for e in V})
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as f:
    for row in rows:
        f.write(json.dumps(row, sort_keys=True) + "\n")
os.replace(tmp, out)
print(json.dumps({"pool_entries": n_pool, "drawn_states": len(V), "drawn_keys_in_eligible_set": len(drawn_seen),
                  "render_excluded": n_excl, "rest_states": len(rows),
                  "per_problem_phase": {p: dict(collections.Counter(r["phase"] for r in rows if r["problem_id"] == p))
                                        for p in sorted({r["problem_id"] for r in rows})},
                  "per_phase": dict(collections.Counter(r["phase"] for r in rows)),
                  "orders": [rows[0]["order"], rows[-1]["order"]] if rows else None}, indent=1))

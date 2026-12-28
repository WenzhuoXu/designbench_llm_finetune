"""Stored score_c2 tables against dopt.score.q_of (coordinator 12-27 point 3): per table, the rows where the old local q_of
and dopt.score.q_of could differ (non-finite objective, ordinary == better, objective <= 0 on the log scale) and every row
whose stored q differs from dopt.score.q_of. Also each stored paired_c2 output's unmatched cells (only_a / only_b).
usage: audit_q.py PROBLEMS.jsonl TABLE.json ... [--paired PAIRED.json ...]   (harness on PYTHONPATH)"""
import json, math, sys
from dopt.score import q_of

args = sys.argv[1:]
pairs = args[args.index("--paired") + 1:] if "--paired" in args else []
args = args[:args.index("--paired")] if "--paired" in args else args
P = {json.loads(l)["problem_id"]: json.loads(l) for l in open(args[0]) if l.strip()}
wit = lambda w: float(w["objective"]) if isinstance(w, dict) else float(w)
LEVEL_A = {"T3_bridge_0011": 553.50, "T3_bridge_0086": 681.84, "T3_bridge_0155": 763.97, "T3_bridge_0227": 424.47,
           "T3_cantilever_0118": 764.56, "T3_cantilever_0244": 825.18, "T3_cantilever_0259": 777.89,
           "T3_cantilever_0316": 1127.06, "T3_tower_0243": 562.64, "T3_tower_0333": 1053.61}
for t in args[1:]:
    rows = json.load(open(t))["episodes"]
    cases, diffs = [], []
    for r in rows:
        p = P[r["problem_id"]]
        o, b = wit(p["witnesses_private"]["ordinary"]), wit(p["witnesses_private"]["better"])
        log = p["objective"].get("q_scale", "linear") == "log"
        for k in ("raw", "fin"):
            v = r.get(k)
            if v is not None and (not math.isfinite(v) or o == b or (log and v <= 0)):
                cases.append((r["episode"], k, v, o, b, log))
            dq = q_of(v, v is not None, p)
            if abs(dq - r["q40_" + k]) > 1e-12:
                diffs.append((r["episode"], k, r["q40_" + k], dq))
            if "q40_%s_levela" % k in r:
                pa = dict(p, witnesses_private=dict(p["witnesses_private"], better={"objective": LEVEL_A[r["problem_id"]]}))
                da = q_of(v, v is not None, pa)
                if abs(da - r["q40_%s_levela" % k]) > 1e-12:
                    diffs.append((r["episode"], k + "_levela", r["q40_%s_levela" % k], da))
    print(f"{t}: rows {len(rows)}, special cases {len(cases)} {cases[:5]}, q differs from dopt.score.q_of {len(diffs)} {diffs[:5]}")
for f in pairs:
    for lab, r in json.load(open(f))["pairs"].items():
        print(f"{f} {lab}: n {r['n']} only_a {r['only_a']} only_b {r['only_b']}")

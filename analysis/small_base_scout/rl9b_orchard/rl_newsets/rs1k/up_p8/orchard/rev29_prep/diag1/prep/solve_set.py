"""solve_set.py OUT N: design 0, stored bases and generated starts of the nine training circuits, solved on the harness and stack of the environment.
One line a design: id, the reading text, the result without the solve times, late_err, the late_err stored by lab27/t1ope."""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dopt.families import load_env
R9 = "/project/community/wxu2/dopt_b1_9b"
SITE = defaultdict(list)
P = {}
for l in open(R9 + "/pool_pkb1/pool.jsonl"):
    e = json.loads(l)
    if e["family_id"] == "T1pub" and e.get("source") == "initial" and int(e["upto"]) == 0:
        P[e["problem_id"].replace("T1pub_", "")] = json.loads(open(R9 + "/pool_pkb1/" + e["log"]).readline())["problem"]
JOBS = [(c, "d0", p["design0"], None) for c, p in P.items()]
for name, cap in (("bases", 6), ("starts", 36)):
    n = defaultdict(int)
    for l in open(R9 + "/gst18_prep/b/bank/" + name + ".jsonl"):
        r = json.loads(l)
        if n[r["c"]] < cap:
            n[r["c"]] += 1
            m = (r["result"]["diagnostics"].get("native") or {}).get("metrics") or {}
            JOBS.append((r["c"], "%s%d" % (name, n[r["c"]]), {"params": r["params"]}, m.get("late_err")))
ENV = {}
def one(j):
    c, k, d, late = j
    e = ENV.get(c) or ENV.setdefault(c, load_env(P[c]))
    r = e.solve(d)
    nat = dict((r.diagnostics or {}).get("native") or {}); nat.pop("cpu_s", None); m = dict(nat.get("metrics") or {}); mine = m.pop("late_err", None); nat["metrics"] = m
    return {"id": c + "/" + k, "text": e.render(r), "obj": r.objective, "feas": r.feasible, "cons": repr(r.constraints), "failure": r.failure,
            "nat": json.dumps(nat, sort_keys=True, default=str), "late": mine, "late_t1ope": late, "ts": m.get("ts_us")}
if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[2])) as ex, open(sys.argv[1], "w") as f:
        for r in ex.map(one, JOBS):
            f.write(json.dumps(r) + "\n")
    print("solved", len(JOBS), "circuits", sorted(P))

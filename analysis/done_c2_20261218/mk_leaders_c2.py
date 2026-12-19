"""Hand-off designs 'finisher alone from design0' for criterion 2, in the leaders format the adopted finishers read.

usage: mk_leaders_c2.py FAMILY PROBLEMS.jsonl OUT.json
One entry per problem: episode '<problem_id>__design0', one leader = the supplied design0 with its stored reading0
objective (call 0). Feasibility is not decided here: each finisher re-solves its start and refuses an infeasible one
(fin_fd code start_not_feasible; fin_t3f / fin_t4 'refused: start not feasible'); a refused start scores 0 by rule.
Episodes of the base lines use the file of record t4rev/finn/leaders.py unchanged.
"""
import json, sys

fam, probf, outf = sys.argv[1:4]
out = []
for l in open(probf):
    p = json.loads(l)
    r0 = p["reading0"]["result"]
    out.append({"family": fam, "episode": "%s__design0" % p["problem_id"], "problem_id": p["problem_id"], "seed": None,
                "B": int(p["budget_B"]), "direction": p["objective"]["direction"], "calls_used": 0,
                "holds": [0] * (int(p["budget_B"]) + 1),
                "leaders": [{"idx": 0, "call": 0, "key": p.get("design0_key"), "design": p["design0"],
                             "objective": r0.get("objective"), "recorded_feasible": r0.get("feasible")}],
                "file": probf})
json.dump(out, open(outf, "w"))
print(fam, len(out), "design0 starts; recorded feasible:", sum(1 for e in out if e["leaders"][0]["recorded_feasible"]))

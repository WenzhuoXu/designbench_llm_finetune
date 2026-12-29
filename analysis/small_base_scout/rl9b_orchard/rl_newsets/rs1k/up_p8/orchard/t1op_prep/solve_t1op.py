#!/usr/bin/env python3
"""Design-0 reading of one T1pub problem from the t1op copies. argv: problem file, line number, output json.
Only the problem's design 0 is solved; every other field of the record is left to write_t1op.py."""
import json, os, sys, time
sys.dont_write_bytecode = True
R9 = "/project/community/wxu2/dopt_b1_9b"
sys.path.insert(0, R9 + "/harness_t1op")
from dopt.families import load_env
from dopt.families.common import reading
rec = json.loads(open(sys.argv[1]).read().splitlines()[int(sys.argv[2])])
env = load_env(rec)
t = time.time()
res = env.solve(rec["design0"])
out = {"problem_id": rec["problem_id"], "reading0": reading(env, res), "solve_seconds": res.solver_seconds}
with open(sys.argv[3] + ".tmp", "w") as f:
    json.dump(out, f)
os.replace(sys.argv[3] + ".tmp", sys.argv[3])
print(rec["problem_id"], "%.1f s" % (time.time() - t), "op rows", len(res.diagnostics["native"].get("op") or []),
      "errors", res.diagnostics["native"].get("errors"), "failure", res.failure, flush=True)

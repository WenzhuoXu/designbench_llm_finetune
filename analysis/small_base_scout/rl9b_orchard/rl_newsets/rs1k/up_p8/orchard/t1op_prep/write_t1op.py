#!/usr/bin/env python3
"""New T1pub problem files from the 13 t1op design-0 readings. Per record only reading0, solve_seconds_design0, solver and
(where device names changed) brief_text change; every other field is the old record's. Old files are only read."""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
R9 = "/project/community/wxu2/dopt_b1_9b"
P = R9 + "/t1op_prep"
sys.path.insert(0, R9 + "/harness_t1op")
from dopt.families import load_env
JOBS = [("heldout", R9 + "/rs1_prep/heldout/T1pub.jsonl", P + "/heldout/T1pub_t1op.jsonl"),
        ("train", R9 + "/lab27/t1c/data/train.jsonl", R9 + "/lab27/t1op/data/train_t1op.jsonl")]
sums = []
for tag, src, dst in JOBS:
    out = []
    for i, line in enumerate(open(src).read().splitlines()):
        old = json.loads(line)
        new = json.loads(line)
        rd = json.load(open("%s/readings/%s_%d.json" % (P, tag, i)))
        assert rd["problem_id"] == old["problem_id"]
        env = load_env(old)
        assert env.key(old["design0"]) == old["design0_key"]
        new["reading0"] = rd["reading0"]
        new["solve_seconds_design0"] = rd["solve_seconds"]
        new["solver"] = env.solver_id()
        new["brief_text"] = env.brief()
        new["interface"] = "t1op (12-28): operating-point table in the readings; MOSFET groups of one role are separate devices"
        ch = [k for k in new if new[k] != old.get(k)]
        print(old["problem_id"], "changed:", ", ".join(ch))
        assert set(ch) <= {"reading0", "solve_seconds_design0", "solver", "brief_text", "interface"}
        out.append(json.dumps(new, ensure_ascii=line.isascii()))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    b = ("\n".join(out) + "\n").encode()
    assert b"\r" not in b
    with open(dst + ".tmp", "wb") as f:
        f.write(b)
    os.replace(dst + ".tmp", dst)
    sums.append("%s  %s" % (hashlib.sha256(b).hexdigest(), dst))
with open(P + "/PROBLEMS_t1op.sha256.tmp", "w") as f:
    f.write("\n".join(sums) + "\n")
os.replace(P + "/PROBLEMS_t1op.sha256.tmp", P + "/PROBLEMS_t1op.sha256")
print("\n".join(sums))

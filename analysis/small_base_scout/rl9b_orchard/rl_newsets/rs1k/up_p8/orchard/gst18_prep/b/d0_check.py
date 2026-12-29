"""Design 0 of the nine training circuits on this copy of lab27/t1ope/stack: the reading text equals the one stored in train_t1op.jsonl (Orchard, t1op stack)."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from dopt.families import load_env

P = [json.loads(l) for l in open(os.environ["GST18_ROOT"] + "/lab27/t1op/data/train_t1op.jsonl")]


def one(p):
    e = load_env(p)
    r = e.solve(p["design0"])
    return p["problem_id"], e.render(r) == p["reading0"]["text"], r.diagnostics["native"]["metrics"].get("ts_us"), r.diagnostics["native"]["metrics"].get("late_err")


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        R = list(ex.map(one, P))
    for r in R:
        print(*r)
    sys.exit(0 if all(r[1] for r in R) else 1)

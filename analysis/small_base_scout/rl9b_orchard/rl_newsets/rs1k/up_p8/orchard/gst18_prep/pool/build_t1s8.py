"""build_t1s8.py OUT: pool_t1s's 3,835 starts with 8 calls stated and the reading printed by t1s8_env.py from the stored result (no solve)."""
import collections
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from dopt.env import Result
from dopt.episode import Episode
from dopt.families import make_env
from dopt_rl import t1s_env, t1s8_env          # noqa: F401  registers T1s, then stage 18's printout

SRC, OUT = "/project/community/wxu2/dopt_b1_9b/pool_t1s", sys.argv[1]
CALLS = 8


def one(e):
    L = [json.loads(l) for l in open(f"{SRC}/{e['log']}")]
    p = dict(L[0]["problem"], budget_B=CALLS)
    env = make_env("T1s")
    env.load(p)
    res = Result.from_json(p["reading0"]["result"])
    p["reading0"] = {"result": p["reading0"]["result"], "text": env.render(res)}
    ep = Episode(p, env, method=L[0]["method"], actor=L[0]["actor"], context_cfg=L[0]["context_cfg"], seed=L[0]["seed"], episode_id=L[0]["episode_id"])
    assert ep.B == CALLS and ep.max_decisions == 3 * CALLS and ep.nodes[0].key == L[1]["node"]["key"]
    with open(f"{OUT}/{e['log']}", "w", encoding="utf-8", newline="\n") as f:
        for r in ep.log_records(None):
            f.write(json.dumps(r) + "\n")
    op = [str(r[0]) for r in (((p["reading0"]["result"].get("diagnostics") or {}).get("native") or {}).get("op") or [])]
    t = p["reading0"]["text"].split("OPERATING POINT\n", 1)
    shown = [l.split()[0] for l in t[1].split("\nMEASUREMENTS", 1)[0].split("\n")[1:]] if len(t) == 2 else []
    return dict(e, remaining=CALLS), len(op), len(shown), len(set(shown)) == len(shown)


if __name__ == "__main__":
    os.makedirs(OUT + "/starts")
    rows = [json.loads(l) for l in open(SRC + "/pool.jsonl")]
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(one, rows, chunksize=32))
    with open(OUT + "/pool.jsonl", "w") as f:
        for r, *_ in R:
            f.write(json.dumps(r) + "\n")
    print("starts", len(R), "op rows stored -> shown", collections.Counter((a, b) for _, a, b, _ in R).most_common(), "one row per device", all(u for *_, u in R))

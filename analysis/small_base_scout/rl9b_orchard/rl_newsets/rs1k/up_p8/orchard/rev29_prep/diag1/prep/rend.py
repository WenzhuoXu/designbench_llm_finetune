"""Stored starts of pool_t1s8v rendered by the training harness: equal to the stored reading text? Then the first solved reply of the walk's T1s sessions."""
import glob, json, os, sys
from dopt.env import Result
from dopt.families import load_env
from dopt_rl import t1s_env, t1s8_env      # noqa: F401
R9 = "/project/community/wxu2/dopt_b1_9b"
n = eq = 0; bad = None
for i, l in enumerate(open(R9 + "/pool_t1s8v/pool.jsonl")):
    if i % 20: continue
    p = json.loads(open(R9 + "/pool_t1s8v/" + json.loads(l)["log"]).readline())["problem"]
    e = load_env(p); q = p["reading0"]["result"]
    if i == 0: print(sorted(q))
    r = Result.from_json(q)
    try: t = e.render(r)
    except Exception as x: t = repr(x)
    n += 1; eq += t == p["reading0"]["text"]
    if t != p["reading0"]["text"] and bad is None: bad = (t[:700], p["reading0"]["text"][:700])
print("starts", n, "render equal", eq); print(bad)
for f in sorted(glob.glob(sys.argv[1] + "/rollouts/*/s48*__s[01].jsonl"))[:2]:
    for x in list(map(json.loads, open(f)))[1:]:
        if x.get("type") == "decision": print(json.dumps(x)[:1800])

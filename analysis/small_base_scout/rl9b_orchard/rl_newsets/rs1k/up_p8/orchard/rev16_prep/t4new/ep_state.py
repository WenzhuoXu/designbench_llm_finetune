"""ep_state.py RUN RECORDS: per open round, each board's calls used, decisions and state; tokens and rates of the finished episodes (stored logs)."""
import collections
import json
import os
import statistics as st
import sys

run, rec = sys.argv[1:3]
q = collections.defaultdict(list)
R = json.load(open(run + "/rounds.json"))
for l in open(rec):
    p = json.loads(l)
    if p["problem_id"] not in R["left_by_d"]:
        q[p["group_id"][-2:]].append(p["problem_id"])
for v in q.values():
    v.sort(key=lambda b: int(b.split("_")[-1]))
S, fin = {}, []
for f in os.listdir(run + "/ep"):
    if f.endswith(".tmp"):
        continue
    b, D, ft = f.split(".")[0], [], None
    for l in open(run + "/ep/" + f):
        r = json.loads(l)
        if r["type"] == "decision":
            D.append(r)
        if r["type"] == "footer":
            ft = r
    calls = sum(int(r["outcome"].get("charged") or 0) for r in D)
    S[b] = (calls, len(D), "done" if not f.endswith(".partial") else "open")
    if S[b][2] == "done":
        g = lambda k: sum(float((r.get("reply") or {}).get(k) or 0) for r in D)        # noqa: E731
        fin.append((b, calls, len(D), round(g("latency_s")), int(g("think_tokens") + g("answer_tokens")), int(g("prompt_tokens")), ft["incumbent"] is not None))
print("rounds complete", R["complete_rounds"], "left by (d)", R["left_by_d"])
for i in range(min(len(v) for v in q.values())):
    print("round", i + 1, "  ".join("%s %s calls %d dec %d %s" % (n, q[n][i][-4:], *S.get(q[n][i], (0, 0, "not started"))) for n in sorted(q)))
for x in sorted(fin):
    print("finished", *x)
if fin:
    print("mean per finished episode: latency s %.0f, decisions %.1f, reply tokens %.0f, prompt tokens %.0f" % tuple(st.mean(x[k] for x in fin) for k in (3, 2, 4, 5)))

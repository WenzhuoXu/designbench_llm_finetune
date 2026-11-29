import collections
import json
import sys
sys.path.insert(0, sys.argv[1])
from llm_finetune.rl_dataxp import turn_grpo as TG

recs = [json.loads(l) for l in open(sys.argv[2])]
samples, st = TG.build_samples(recs, 0.1)
print(json.dumps({k: v for k, v in st.items() if k != "families"}))
by = collections.defaultdict(list)
for r in recs:
    t = (r["episode"].get("turns") or [None])[0]
    if t is None or t.get("V") is None:
        continue
    by[r["variant"]].append((t["V"], t.get("charged") or 0, any(not c.get("parse") for c in t.get("calls") or []),
                             (t.get("commit") or {}).get("cached")))
for v, xs in sorted(by.items()):
    n = len(xs)
    Vs = [x[0] for x in xs]
    print("%-10s n %4d  V mean %+.3f  V=1 %.3f  V=-.5 %.3f  k %.2f  called %.3f  cached %.3f" % (
        v, n, sum(Vs) / n, sum(1 for x in Vs if x == 1.0) / n, sum(1 for x in Vs if x == -0.5) / n,
        sum(x[1] for x in xs) / n, sum(1 for x in xs if x[2]) / n, sum(1 for x in xs if x[3]) / n))
# groups: share with mixed outcomes
g = collections.defaultdict(list)
for r in recs:
    t = (r["episode"].get("turns") or [None])[0]
    if t is not None and t.get("V") is not None:
        g[r["group"]].append(t["V"] - 0.1 * (t.get("charged") or 0))
full = [v for v in g.values() if len(v) == 8]
print("complete groups %d, zero-variance %d" % (len(full), sum(1 for v in full if max(v) - min(v) < 1e-12)))

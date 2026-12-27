"""drop.py: backbone rows (cs3 round 3 and lab27 step 8) that are not in cs4, by family and phase; T3: joint moves among kept and dropped; supervised tokens."""
import collections, glob, hashlib, json, re
from c3 import w
def key(r): return hashlib.sha1((r["problem_id"] + r["messages"][-1]["content"] + str(len(r["messages"]))).encode()).hexdigest() if "messages" in r else r["h"]
mean = lambda v: sum(v) / len(v) if v else float("nan")
R = collections.defaultdict(dict)
for f in sorted(glob.glob("x/*")):
    n = f.split("/")[-1].split(".")[0]
    for l in open(f):
        r = json.loads(l)
        if r["fam"] not in ("T1", "T1pub", "T3") or w(r) == "9b": continue
        ms = r["messages"]
        R[(n, r["fam"])].setdefault(key(r), dict(sup=r["sup"], joint="MOVE_JOINT(" in ms[-1]["content"].split("ACTION:")[-1], nofe="no feasible design yet" in ms[-2]["content"], ep=r.get("episode_id"), call=r.get("call")))
for fam in ("T1", "T1pub", "T3"):
    old = {**R[("cs3", fam)], **R[("s8", fam)]}; new = R[("cs4", fam)]
    for nm, f in (("before feasible", lambda x: x["nofe"]), ("after feasible", lambda x: not x["nofe"])):
        a = [x for k, x in old.items() if f(x)]; d = [x for k, x in old.items() if f(x) and k not in new]
        print("#drop", fam, nm, "distinct backbone rows", len(a), "tokens", round(sum(x["sup"] for x in a) / 1e6, 2), "| not in cs4", len(d), "tokens", round(sum(x["sup"] for x in d) / 1e6, 2), "| joint move share all", round(mean([x["joint"] for x in a]), 3), "dropped", round(mean([x["joint"] for x in d]), 3))

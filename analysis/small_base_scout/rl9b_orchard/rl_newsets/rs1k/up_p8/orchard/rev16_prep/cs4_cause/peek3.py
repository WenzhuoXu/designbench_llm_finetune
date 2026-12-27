import json, glob, sys
f = "../cs4_eval/meas/runs/sft/episodes_T3/cs4_qwen35_9b_ft1/T3_bridge_0011__s0.jsonl"
for i, l in enumerate(open(f)):
    r = json.loads(l)
    r.pop("witnesses_private", None)
    if isinstance(r.get("problem"), dict): r["problem"].pop("witnesses_private", None)
    if i in (0, 1, 2, 3, 4, 20):
        s = {k: (v if len(json.dumps(v)) < 300 else "<%d> %s" % (len(json.dumps(v)), json.dumps(v)[:260])) for k, v in r.items() if "witness" not in k}
        print(i, json.dumps(s)[:3000])
seen = set()
from c3 import w
print("#####")
for f in sorted(glob.glob("x/*")):
    n = f.split("/")[-1].split(".")[0]
    for l in open(f):
        r = json.loads(l)
        if r["fam"] != "T3": continue
        k = (n, w(r), r.get("phase"))
        if k in seen: continue
        seen.add(k)
        print("=====", k, {a: (b if not isinstance(b, (list, str)) or len(b) < 80 else len(b)) for a, b in r.items()})
        if n == "cs4":
            print(r["messages"][1]["content"][-900:]); print("---U", r["messages"][-2]["content"][-1400:]); print("---A", r["messages"][-1]["content"][-900:])

# 4 stored turns per family (2 closed, 2 capped z_27B; Gate 5 passed), both sides: the finished 98v4d requests
import json, os, sys, random, collections
sys.path.insert(0, sys.argv[1])
import cbd_cond as K
R9 = "/project/community/wxu2/dopt_b1_9b"
lw = json.load(open(R9 + "/cbd1_build/lcapw.json"))["families"]
T = {t["turn_id"]: t for t in K.read_jsonl(R9 + "/cbd1_s4/turns.jsonl")}
from dopt.parse import parse_answer
fs = sorted(os.listdir(R9 + "/cbd1_s4b/gen/turns")); random.Random(5).shuffle(fs)
need = collections.Counter(); out = []
for f in fs:
    u = json.load(open(R9 + "/cbd1_s4b/gen/turns/" + f))
    if (u.get("drop") or "").startswith("gate5") or u["turn_id"] not in T:
        continue
    t = T[u["turn_id"]]; c = "capped" if t.get("think_end") == "budget" else "closed"
    if t["stream"] != "s1" or need[(t["family"], c)] >= 2:
        continue
    pn = parse_answer(u["neg"].get("answer") or "")
    if pn.get("error"):
        continue
    need[(t["family"], c)] += 1
    fl = lw[t["family"]]; x = K.render_prompt(u["x"]["messages"])
    z27, a27 = t.get("reasoning") or "", t.get("answer") or ""
    zn, an = u["neg"].get("reasoning") or "", u["neg"].get("answer") or ""
    for sd, src, ans, act, par in (("y+", z27, a27, t["action_text"], t["parent"]), ("y-", zn, an, pn["action_text"], pn["parent"])):
        out.append({"turn_id": t["turn_id"], "family": t["family"], "end": c, "side": sd, "action": act, "parent": par,
                    "cap": int(fl["L_cap"]), "content": K.build_request(x, src, ans, min(int(fl["W_q50"]), len(src.split())), int(fl["L_cap"]), False)})
    if len(out) >= 24:
        break
json.dump(out, open(sys.argv[2], "w"))
print(len(out), dict(need))

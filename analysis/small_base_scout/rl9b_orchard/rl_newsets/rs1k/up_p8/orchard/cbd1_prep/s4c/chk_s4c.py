# plumbing check of cbd_cond.cond_turn on stored 98v4b units with the condenser call stubbed (no server)
import json, os, sys, collections
sys.path.insert(0, sys.argv[1])
import cbd_cond as K
R9 = "/project/community/wxu2/dopt_b1_9b"
lw = json.load(open(R9 + "/cbd1_build/lcapw.json"))["families"]
tok9 = K._tok(R9 + "/merged_fcr1g17")
T = {t["turn_id"]: t for t in K.read_jsonl(R9 + "/cbd1_s4/turns.jsonl")}
def stub(url, content, max_tokens, seed, greedy):
    src = content.split("SOURCE_THOUGHT:\n", 1)[1].split("\n\nSOURCE_ANSWER:\n")[0]
    act = STATE["act"]
    return ("<think>" + " ".join(src.split()[:300]) + f" So I apply {act} on parent #{STATE['par']}.</think>\n"
            "<rationale>The binding constraint is relieved by this edit.</rationale>"), "stop"
K.call = stub
STATE = {}
seen = collections.Counter(); n = 0
for f in sorted(os.listdir(R9 + "/cbd1_s4b/gen/turns")):
    u = json.load(open(R9 + "/cbd1_s4b/gen/turns/" + f))
    t = T[u["turn_id"]]
    if (u.get("drop") or "").startswith("gate5") or seen[(t["family"], t["think_end"])] >= 1:
        continue
    seen[(t["family"], t["think_end"])] += 1
    STATE.update(act=t["action_text"], par=t["parent"])
    fl = lw[t["family"]]
    r = K.cond_turn(t, u, "x", tok9, int(fl["L_cap"]), float(fl["W_q50"]), None)
    ps = [s["fails"] for s in r.get("pos_samples", [])]; ns = [s["fails"] for s in r.get("neg_samples", [])]
    out = {"fam": t["family"], "capped": r["capped"], "drop": r.get("drop"), "pos_fails": ps[:2], "neg_fails": ns[:2]}
    if "pos" in r:
        for k in ("pos", "neg_side"):
            sd = r[k]; out[k] = (len(sd["ids"]), sd["z_len"], len(sd["mask"]) - sum(sd["mask"]), K.span_tokens(sd))
        out["mask_pos"], out["mask_neg"] = r["mask_pos"], r["mask_neg"]
        out["pos_tail"] = tok9.decode(r["pos"]["ids"][-60:])
    print(json.dumps(out)[:900])

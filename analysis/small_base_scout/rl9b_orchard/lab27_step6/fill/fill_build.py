# coordinator 12-13 19:0x: Orchard's stage-84 list for run 2 (the wrapper reruns lab27_chain_t1c.sh, which reads
# states_orch.jsonl afresh). Orchard works from the end of the list (run/ORDER_REVERSE), so the new list is
#   [237 extra states, orders 7000..7236 ascending]  +  [the current 293]  +  [drc's T1pub_6043..6062 from states_t1pub_v3]
# and run 2 takes drc's 20 states first (only their step-4-role units are claimable: drc's g27 units are done there or
# held by claims), then the tail 10, then the extra states from the far end (7236 down) on any slot with nothing of the
# 375 left. The extra states are not in states_t1pub_v3.jsonl, so stage 85 neither waits for nor scores them.
# python3 fill_build.py X REST OUT
import json, os, sys
X, rest, out = sys.argv[1:4]
cur = [l for l in open(os.path.join(X, "states_orch.jsonl"), encoding="utf-8") if l.strip()]
v3 = {}
for l in open(os.path.join(X, "states_t1pub_v3.jsonl"), encoding="utf-8"):
    if l.strip():
        v3[json.loads(l)["sid"]] = l
rl = [l for l in open(rest, encoding="utf-8") if l.strip()]
assert len(cur) == 293 and len(v3) == 375 and len(rl) == 237, (len(cur), len(v3), len(rl))
cs = [json.loads(l)["sid"] for l in cur]
drc20 = [v3["T1pub_%d" % o] for o in range(6043, 6063)]
rs = [json.loads(l) for l in rl]
assert [e["order"] for e in rs] == list(range(7000, 7237))
assert all(json.loads(l)["hzn1"] is None for l in drc20)
assert all(e["hzn1"] is None for e in rs)
assert not set(e["sid"] for e in rs) & set(v3)
assert not set(cs) & set("T1pub_%d" % o for o in range(6043, 6063))
assert set(cs) <= set(v3)
miss = [e["log"] for e in rs if not os.path.exists(os.path.join(X, "pool2", e["log"]))]
assert not miss, miss[:3]
lines = rl + cur + drc20
sids = [json.loads(l)["sid"] for l in lines]
assert len(sids) == len(set(sids)) == 550
with open(out, "w", encoding="utf-8") as f:
    for l in lines:
        f.write(l if l.endswith("\n") else l + "\n")
print("states_orch new:", len(lines), "= extra", len(rl), "+ current", len(cur), "+ drc", len(drc20))

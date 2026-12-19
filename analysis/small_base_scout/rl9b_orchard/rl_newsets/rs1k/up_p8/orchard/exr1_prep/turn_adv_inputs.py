"""K table and scale S that one update's advantages used (inputs of turn_adv_readout.py). Reads; writes two small JSONs.
K = the stage yaml's dopt.pkpo_K updated by the run's k_table file(s); S before update STEP = adv_scale.json if its
last folded step is STEP - 1, else unfolded with the train log's dopt/adv_range of the later steps (EMA beta).
usage: python3 turn_adv_inputs.py YAML RUN STEP OUT_PREFIX [K_TABLE...]
"""
import json
import re
import sys

yml, run, step, pre = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
m = re.search(r"^\s*pkpo_K:\s*(\{[^}]*\})", open(yml).read(), re.M)
K = json.loads(m.group(1))
for kt in sys.argv[5:]:
    K.update(json.load(open(kt)).get("K", {}))
sc = json.load(open(run + "/adv_scale.json"))
S, b, done = dict(sc["S"]), float(sc.get("beta", 0.2)), sorted(int(s) for s in sc["steps"])
log = open(run + "/logs/train_gpg.log", errors="replace").read().splitlines()
self_unfold = []
for t in [s for s in done if s >= step][::-1]:
    lns = [l for l in log if re.search(r"\bstep:%d\b" % t, l) and "timing_s/step:" in l]
    if not lns:                       # folded but never logged (stopped before its step line): turn_adv_readout
        self_unfold.append(t)         # unfolds it with the ranges it recomputes (they do not depend on S)
        continue
    ln = lns[-1]
    for c, v in re.findall(r"dopt/adv_range/([^:\s]+):([0-9.eE+-]+)", ln):
        if c in S:
            S[c] = (S[c] - b * float(v)) / (1.0 - b)
json.dump(K, open(pre + "_K.json", "w"))
json.dump({"S": S, "gain": sc.get("gain", 1.0), "unfolded_steps": [s for s in done if s >= step],
           "self_unfold": self_unfold, "beta": b}, open(pre + "_S.json", "w"))
print(K, {"S": S, "unfolded": [s for s in done if s >= step], "last_steps": done[-3:]})

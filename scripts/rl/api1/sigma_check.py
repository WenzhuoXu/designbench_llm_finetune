import collections
import json
import sys

st = {json.loads(l)["sid"]: json.loads(l) for l in open(sys.argv[1])}
g = [json.loads(l) for l in open(sys.argv[2])]
c = collections.defaultdict(collections.Counter)
sig = collections.defaultdict(list)
for r in g:
    s = st[r["sid"]]
    v = s["variant"]
    c[v]["states"] += 1
    c[v]["replay_bad"] += int(not r["replay_ok"])
    c[v]["sigma_none"] += int(r["sigma"] is None)
    c[v]["sigma_zero"] += int(r["sigma"] is not None and r["sigma"] <= 1e-12)
    c[v]["long"] += int(bool(s.get("long")))
    c[v]["feasible_move"] += int(r["n_feasible"] > 0)
    c[v]["legal"] += r["n_legal"]
    c[v]["applied"] += r["n_applied"]
    if r["sigma"]:
        sig[v].append(r["sigma"])
    c[v]["t0"] += int(s["state0"]["t"] == 0)
for v in sorted(c):
    x = c[v]
    ss = sorted(sig[v])
    print("%-10s states %4d (t=0 %3d) replay_bad %d sigma None %d zero %d long %d | legal/state %.0f applied %.0f | "
          "states with a feasible legal move %.2f | sigma median %.4g" % (
              v, x["states"], x["t0"], x["replay_bad"], x["sigma_none"], x["sigma_zero"], x["long"],
              x["legal"] / x["states"], x["applied"] / x["states"], x["feasible_move"] / x["states"],
              ss[len(ss) // 2] if ss else float("nan")))

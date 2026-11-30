"""api1 S0s (coordinator's order 11-30): per turn sample, the 13 candidate labels of labels_rho.py (same definitions,
copied verbatim) and the reply facts, from a sample run's raw.jsonl; one small JSON line per sample, so the analysis
can run where the sketches are without the token ids.
usage: python s0s_labels.py RAW.jsonl OUT.jsonl
"""
import json
import math
import sys


def labels(r):
    ep = r["episode"]
    t = (ep.get("turns") or [None])[0]
    if ep.get("crashed") or t is None or t.get("V") is None:
        return None
    com = t.get("commit") or {}
    applied = bool(com.get("applied"))
    k = float(t.get("charged") or 0)
    s0 = t["state0"]
    sigma = (ep.get("api_state") or {}).get("sigma")
    dphi = float(t["phi_after"]) - float(s0["phi"]) if applied else None
    sign, z = -1.0, -2.0
    if applied:
        if r["variant"] == "photonics" and s0.get("bad0") is not None:
            b1 = float((t.get("metrics_after") or {}).get("min_feature_violations") or 0.0)
            db = int(round(b1)) - int(round(float(s0["bad0"])))
        else:
            db = 0
        if db != 0:
            sign, z = (1.0 if db < 0 else -1.0), (2.0 if db < 0 else -2.0)
        else:
            sign = 0.0 if abs(dphi) <= 1e-12 else math.copysign(1.0, dphi)
            z = dphi / sigma if sigma else (0.0 if abs(dphi) <= 1e-12 else math.copysign(2.0, dphi))
    called = any(not c.get("parse") for c in t.get("calls") or [])
    L = {"r": float(t["V"]) - 0.1 * k, "V": float(t["V"]), "a_ref": 0.0 if applied else -1.0,
         "b_feas": 1.0 if t.get("feasible_after") else 0.0, "c_sign": sign, "d_z": z,
         "e_callimp": 1.0 if (called and applied and sign > 0) else 0.0}
    for x in ("a_ref", "b_feas", "c_sign", "d_z", "e_callimp", "V"):
        L[x + "-0.1k"] = L[x] - 0.1 * k
    return L


n = 0
with open(sys.argv[2], "w") as fo:
    for line in open(sys.argv[1]):
        if not line.strip():
            continue
        r = json.loads(line)
        ep = r["episode"]
        t = (ep.get("turns") or [None])[0]
        reps = []
        for x in (t.get("replies") if t else None) or []:
            ids, f = x.get("token_ids") or [], x.get("forced")
            reps.append({"completion_tokens": x.get("completion_tokens"), "think_forced": bool(x.get("think_forced")),
                         "finish": x.get("finish"), "n_ids": len(ids), "forced": f,
                         "n_think": (int(f[0]) if f else None)})
        fo.write(json.dumps({"key": r["key"], "group": r["group"], "variant": r["variant"], "member": r.get("member"),
                             "crashed": bool(ep.get("crashed")), "labels": labels(r), "replies": reps,
                             "effort": (ep.get("api") or {}).get("reasoning_effort"),
                             "think_cap": (ep.get("api") or {}).get("think_cap")}) + "\n")
        n += 1
print("labels: %d samples -> %s" % (n, sys.argv[2]))

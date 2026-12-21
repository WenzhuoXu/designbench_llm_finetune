"""CBR1_CAUSE part 2 (coordinator 12-21): stored records only, CPU. Reads OUT/B_sessions.jsonl and OUT/A_metrics.json of
cbr1_cause.py. usage: python cbr1_cause2.py OUT
F  think length against the recomputed advantage (impl_cbr1 adv.dopt_fcr1_advantages, logged S): per cell and update,
   |A| w-weighted mean think tokens of A > 0 and A < 0 trained rows, budget-ended rows' A, members dropped as invalid.
G  held-out T2pub per call: paired q at calls 1-10, per-verb share / improvement / divergence, MOVE_CP step sizes."""
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

W = "/project/community/wxu2/dopt_b1_9b"
sys.path.insert(0, W + "/impl_cbr1")
from dopt_rl import adv as ADV                      # noqa: E402

OUT = sys.argv[1]
EV = {"cbr1": (W + "/cbr1_eval/meas/runs/sft", "cbr1_qwen35_9b_g7"),
      "fcr1": (W + "/fcr1_eval/meas/runs/sft", "fcr1_qwen35_9b_g17")}
CELLS = ["T3|improve", "T3|repair", "T4|improve", "T4|repair", "T1pub|repair"]
K_OF = {"T3|improve": 4, "T1pub|repair": 1, "T4|improve": 3, "T3|repair": 1, "T4|repair": 1}
EPS = 1e-9


def mean_se(v):
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    if not v:
        return None, None, 0
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, None, len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)), len(v)


def verb(t):
    return re.split(r"[\(\[]", t or "")[0].strip()


steps = {int(k): v for k, v in json.load(open(OUT + "/A_metrics.json")).items()}
sess = [json.loads(l) for l in open(OUT + "/B_sessions.jsonl")]
by_step = defaultdict(list)
for r in sess:
    by_step[r["step"]].append(r)
F = {}
agg = defaultdict(lambda: defaultdict(float))
for st in sorted(by_step):
    d = steps.get(st)
    if not d or not d.get("dopt/adv_ref"):
        continue
    S = {c: d["dopt/adv_ref"] / d[f"dopt/adv_mult/{c}"] for c in CELLS if d.get(f"dopt/adv_mult/{c}")}
    rows = []
    for r in by_step[st]:
        fam, ph = r["cell"].split("|")
        for t in r["turns"]:
            rows.append({"uid": r["uid"], "sess": r["sess"], "j": t["j"], "family_id": fam, "phase0": ph,
                         "pv": r["pv"] if t["j"] == 0 else None, "Gp": r["Gp"] if t["j"] == 0 else None,
                         "D": r["D"] if t["j"] == 0 else None, "kind": t["kind"], "think_end": t["think_end"],
                         "think_tokens": t["think_tokens"], "_cell": r["cell"], "_L": r["n_dec"]})
    a, _rg, _v, w = ADV.dopt_fcr1_advantages(rows, K_OF, S, gain=1.0, all_turns=frozenset({"T3|improve"}))
    out = {}
    for c in CELLS:
        ids = [i for i, x in enumerate(rows) if x["_cell"] == c and abs(a[i]) > EPS]
        pos = [i for i in ids if a[i] > 0]
        neg = [i for i in ids if a[i] < 0]
        wt = lambda I: sum(abs(a[i]) * w[i] for i in I) or 1.0
        th = lambda I: sum(abs(a[i]) * w[i] * float(rows[i]["think_tokens"] or 0) for i in I) / wt(I)
        bud = [i for i in ids if rows[i]["think_end"] == "budget"]
        out[c] = {"trained": len(ids), "think_pos": th(pos) if pos else None, "think_neg": th(neg) if neg else None,
                  "budget_rows_trained": len(bud), "budget_A_mean": mean_se([a[i] for i in bud])[0],
                  "nonbudget_A_mean": mean_se([a[i] for i in ids if rows[i]["think_end"] != "budget"])[0]}
        for i in ids:
            g = agg[c]
            g["n"] += 1
            g["w"] += abs(a[i]) * w[i]
            g["sA_think"] += a[i] * w[i] * float(rows[i]["think_tokens"] or 0)
            g["sA"] += a[i] * w[i]
            g["s_think"] += abs(a[i]) * w[i] * float(rows[i]["think_tokens"] or 0)
            if rows[i]["think_end"] == "budget":
                g["budget_n"] += 1
                g["budget_sA"] += a[i] * w[i]
        if c == "T3|improve":
            L = defaultdict(list)
            for i in ids:
                if rows[i]["j"] == 0:
                    L[min(int(rows[i]["_L"] or 0), 4)].append(a[i])
            out[c]["A_j0_by_L"] = {k: mean_se(v)[:2] + (len(v),) for k, v in sorted(L.items())}
    # sessions dropped from the return term because a trained row is invalid (budget / refused / malformed / unfinished)
    inval = defaultdict(lambda: [0, 0])
    for r in by_step[st]:
        trained = r["turns"] if r["cell"] == "T3|improve" else r["turns"][:1]
        bad = any(t["kind"] in ("refused", "malformed", "unfinished") or t["think_end"] == "budget"
                  or float(t["think_tokens"] or 0) >= 8000 for t in trained)
        inval[r["cell"]][0] += 1
        inval[r["cell"]][1] += int(bad)
    out["sessions_invalid"] = {c: {"sessions": v[0], "invalid": v[1]} for c, v in inval.items()}
    F[st] = out
# cov of A with think length over all updates: sum(A w (think - mean think)) / sum(|A| w), by cell
F["all"] = {}
for c, g in agg.items():
    mt = g["s_think"] / g["w"] if g["w"] else None
    F["all"][c] = {"trained": g["n"], "think_absA_weighted": mt,
                   "cov_A_think_per_absA": (g["sA_think"] - g["sA"] * mt) / g["w"] if g["w"] else None,
                   "budget_rows_trained": g["budget_n"], "budget_sum_Aw": g["budget_sA"]}
json.dump(F, open(OUT + "/F_think_adv.json", "w"), indent=1)

# ── G. held-out T2pub per call ────────────────────────────────────────────────────────────────────────────────────
G = {"q_by_call": {}, "verbs": {}}
qs = defaultdict(dict)
vstat = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
mags = defaultdict(lambda: defaultdict(list))
for arm, (base, name) in EV.items():
    for p in sorted(glob.glob(f"{base}/episodes_T2pub/{name}/*.jsonl")):
        L = [json.loads(l) for l in open(p) if l.strip()]
        pid, s = os.path.basename(p)[:-6].rsplit("__s", 1)
        foot = L[-1] if L[-1].get("type") == "footer" else {}
        qs[(pid, int(s))][arm] = (foot.get("score") or {}).get("q") or []
        dec = [x for x in L if x.get("type") == "decision"]
        best = None
        sup = next((x for x in L if x.get("type") == "supplied"), None)
        if sup and isinstance(sup.get("node"), dict) and (sup["node"].get("result") or {}).get("feasible"):
            best = sup["node"]["result"].get("objective")
        for x in dec:
            oc = x.get("outcome") if isinstance(x.get("outcome"), dict) else {}
            at = oc.get("action_text") or ""
            vs = [verb(pt) for pt in (re.findall(r"[A-Z_]+\([^\)]*\)", at) or [at])]
            key = vs[0] if len(vs) == 1 else "BUNDLE"
            n = x.get("node") if isinstance(x.get("node"), dict) else None
            res = (n or {}).get("result") or {}
            imp = bool(res.get("feasible") and res.get("objective") is not None and (best is None or res["objective"] < best))
            if imp:
                best = res["objective"]
            st = vstat[arm][key]
            st["n"] += 1
            st["improve"] += int(imp)
            st["divergence"] += int(oc.get("kind") == "divergence")
            st["infeasible"] += int(bool(n) and not res.get("feasible"))
            st["budget"] += int((x.get("reply") or {}).get("think_end") == "budget")
            for pt in re.findall(r"MOVE_CP\([^\)]*\)", at):
                ns = re.findall(r"-?\d+\.\d+|-?\d+", pt)
                if ns:
                    mags[arm]["MOVE_CP"].append(abs(float(ns[-1])))
for c in (1, 2, 3, 5, 10, 20, 30, 40):
    dif = defaultdict(list)
    for (pid, s), d in qs.items():
        if "cbr1" in d and "fcr1" in d and len(d["cbr1"]) > c and len(d["fcr1"]) > c:
            dif[pid].append(d["cbr1"][c] - d["fcr1"][c])
    G["q_by_call"][c] = mean_se([sum(v) / len(v) for v in dif.values()])
for arm in EV:
    G["verbs"][arm] = {k: {kk: vv for kk, vv in v.items()} for k, v in vstat[arm].items()}
    m = sorted(mags[arm]["MOVE_CP"])
    G[f"MOVE_CP_{arm}"] = {"n": len(m), "q25": m[len(m) // 4] if m else None, "median": m[len(m) // 2] if m else None,
                           "q75": m[3 * len(m) // 4] if m else None, "q90": m[9 * len(m) // 10] if m else None}
json.dump(G, open(OUT + "/G_t2pub_calls.json", "w"), indent=1)
print("done")

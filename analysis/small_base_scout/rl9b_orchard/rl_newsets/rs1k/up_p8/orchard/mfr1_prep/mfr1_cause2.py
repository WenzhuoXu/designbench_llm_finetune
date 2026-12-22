"""MFR1_CAUSE part 2: held-out T3 behaviour after first feasibility, mfr1g7 vs fcr1g17 (stored episodes only; the
CBR1_CAUSE section 1.5 measures without the witness levels). usage: python mfr1_cause2.py OUT"""
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict


def class_key(design):
    inst = [int(v) for v in design.get("installed") or []]
    mats = [m if i else "-" for m, i in zip(design.get("mat") or [], inst)]
    return hashlib.sha1(json.dumps([inst, mats, design.get("offset")], sort_keys=True).encode()).hexdigest()[:16]


def sig(d, d0):
    a = [int(v) for v in (d or {}).get("installed") or []]
    b = [int(v) for v in (d0 or {}).get("installed") or []]
    ma, mb = list((d or {}).get("mat") or []), list((d0 or {}).get("mat") or [])
    mat = any(x and y and i < len(ma) and i < len(mb) and ma[i] != mb[i] for i, (x, y) in enumerate(zip(a, b)))
    return (int(a != b), int(mat), int((d or {}).get("offset") != (d0 or {}).get("offset")))


def sigs(t):
    return "".join("IMO"[i] if t[i] else "-" for i in range(3))


def mean_se(v):
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    if not v:
        return None, None, 0
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, None, len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)), len(v)


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def verb(t):
    return re.split(r"[\(\[]", t or "")[0].strip()


def oc_of(x):
    return x.get("outcome") if isinstance(x.get("outcome"), dict) else {}

W = "/project/community/wxu2/dopt_b1_9b"
EV = {"mfr1": W + "/mfr1_eval/meas/runs/sft/episodes_T3/mfr1_qwen35_9b_g7",
      "fcr1": W + "/fcr1_eval/meas/runs/sft/episodes_T3/fcr1_qwen35_9b_g17"}
OUT = sys.argv[1]
rows = []
for arm, base in EV.items():
    for p in sorted(glob.glob(base + "/*.jsonl")):
        L = load(p)
        pid, s = os.path.basename(p)[:-6].rsplit("__s", 1)
        sup = next((x for x in L if x.get("type") == "supplied"), None)
        dec = [x for x in L if x.get("type") == "decision"]
        nodes = {}
        if sup and isinstance(sup.get("node"), dict):
            nodes[sup["node"]["id"]] = sup["node"]
        for x in dec:
            if isinstance(x.get("node"), dict):
                nodes[x["node"]["id"]] = x["node"]
        d0 = sup["node"]["design"] if sup and isinstance(sup.get("node"), dict) else None
        feas = [n["call"] for n in nodes.values() if (n.get("result") or {}).get("feasible") and n.get("call") is not None]
        cf = min(feas) if feas else None
        best, bd, inc_cls, inc_ch, post_new, post_new_feas = None, None, None, 0, 0, 0
        sg = defaultdict(int)
        for n in sorted(nodes.values(), key=lambda n: n.get("call") or 0):
            res = n.get("result") or {}
            ck = class_key(n["design"])
            par = nodes.get(n.get("parent"))
            if cf is not None and (n.get("call") or 0) > cf and par is not None and class_key(par["design"]) != ck:
                post_new += 1
                post_new_feas += int(bool(res.get("feasible")))
                sg[sigs(sig(n["design"], par["design"]))] += 1
            if res.get("feasible") and (best is None or res["objective"] < best):
                if inc_cls is not None and ck != inc_cls:
                    inc_ch += 1
                best, bd, inc_cls = res["objective"], n["design"], ck
        tt = [(x.get("reply") or {}) for x in dec]
        post = [x for x in dec if cf is not None and (oc_of(x).get("call") or 10 ** 9) > cf]
        foot = L[-1] if L and L[-1].get("type") == "footer" else {}
        rows.append({"arm": arm, "pid": pid, "seed": int(s), "first_feas": cf, "post_class_moves": post_new,
                     "post_class_moves_feas": post_new_feas, "move_sigs": dict(sg), "inc_class_changes": inc_ch,
                     "end_mass": best, "end_sig_vs_d0": sigs(sig(bd, d0)) if bd and d0 else None,
                     "end_cls_d0": bool(bd and d0 and class_key(bd) == class_key(d0)),
                     "S_B": (foot.get("score") or {}).get("S_B"), "decisions": len(dec),
                     "budget": sum(1 for t in tt if str(t.get("think_end")) == "budget"),
                     "post_decisions": len(post),
                     "post_refused": sum(1 for x in post if oc_of(x).get("kind") == "refused"),
                     "post_budget": sum(1 for x in post if str((x.get("reply") or {}).get("think_end")) == "budget"),
                     "post_verbs": dict((v, sum(1 for x in post if verb(oc_of(x).get("action_text")) == v))
                                        for v in {verb(oc_of(x).get("action_text")) for x in post})})
S = {}
for arm in EV:
    sel = [r for r in rows if r["arm"] == arm]
    ms, vb = defaultdict(int), defaultdict(int)
    for r in sel:
        for k, v in r["move_sigs"].items():
            ms[k] += v
        for k, v in r["post_verbs"].items():
            vb[k] += v
    es = defaultdict(int)
    for r in sel:
        if r["end_sig_vs_d0"]:
            es[r["end_sig_vs_d0"]] += 1
    S[arm] = {"episodes": len(sel), **{k: mean_se([r[k] for r in sel]) for k in
              ("first_feas", "post_class_moves", "post_class_moves_feas", "inc_class_changes", "S_B", "post_decisions",
               "post_refused", "post_budget")},
              "episodes_inc_change": sum(1 for r in sel if r["inc_class_changes"] > 0),
              "end_cls_d0": sum(1 for r in sel if r["end_cls_d0"]), "end_sig_vs_d0": dict(es),
              "move_sigs": dict(ms), "post_verbs": dict(vb)}
pr = defaultdict(dict)
for r in rows:
    pr[(r["pid"], r["seed"])][r["arm"]] = r
for k in ("post_class_moves", "post_class_moves_feas", "inc_class_changes", "S_B", "post_budget", "post_refused"):
    byp = defaultdict(list)
    for (pid, s), d in pr.items():
        if "mfr1" in d and "fcr1" in d and d["mfr1"][k] is not None and d["fcr1"][k] is not None:
            byp[pid].append(d["mfr1"][k] - d["fcr1"][k])
    S[f"diff_{k}"] = mean_se([sum(v) / len(v) for v in byp.values()])
byp = defaultdict(list)
for (pid, s), d in pr.items():
    if "mfr1" in d and "fcr1" in d and d["mfr1"]["end_mass"] and d["fcr1"]["end_mass"]:
        byp[pid].append(d["mfr1"]["end_mass"] / d["fcr1"]["end_mass"])
S["end_mass_ratio_mfr1_over_fcr1"] = mean_se([sum(v) / len(v) for v in byp.values()])
os.makedirs(OUT, exist_ok=True)
json.dump(S, open(OUT + "/G_t3_heldout.json", "w"), indent=1)
with open(OUT + "/G_t3_episodes.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("done", len(rows))

"""CBD1_CAUSE second pass (stored files only, CPU): usage python cbd1_cause2.py OUTDIR
F  form markers of the training thoughts (y+ / y- think spans of cbd1_s5d/data/pairs.jsonl, decoded) by family and
   stream, the same markers as cbd1_cause.py's reply markers, so the held-out replies can be set against them.
V  verb mix per family and arm on held-out solves; relative improvement of the incumbent per raise
   (|obj_new - obj_prev| / |obj_prev| between consecutive feasible incumbents), per family and arm.
P  T1pub Peng_ACBC per arm and seed: first feasible call, calls (of 40) violating each constraint, the no-settle
   reading (Ts margin -1e6), edits per call, verbs."""
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

R9 = "/project/community/wxu2/dopt_b1_9b"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
ARMS = {"cbd1": R9 + "/cbd1e_eval/meas/runs/sft/episodes_{f}/cbd1_qwen35_9b_g19",
        "fcr1": R9 + "/fcr1_eval/meas/runs/sft/episodes_{f}/fcr1_qwen35_9b_g17"}
FAMS = ["T1pub", "T2pub", "T3", "T4"]
FORM = {"commit": re.compile(r"\bI commit to\b"), "design_open": re.compile(r"^\s*(Design|The current design|I am looking at|I'm looking at) "),
        "let_me": re.compile(r"\bLet me\b"), "we_need": re.compile(r"\bWe need\b"), "wait": re.compile(r"\b(Wait|Hmm|Actually)\b"),
        "bullets": re.compile(r"^\s*([-*]|\d+\.)\s", re.M)}


def marks(txt):
    return {k: (len(p.findall(txt)) if k == "bullets" else int(bool(p.search(txt)))) for k, p in FORM.items()}


def avg(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


# ── F ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(R9 + "/merged_fcr1g17")
F = defaultdict(lambda: defaultdict(list))
for l in open(R9 + "/cbd1_s5d/data/pairs.jsonl"):
    p = json.loads(l)
    for side in ("pos", "neg"):
        sd = p[side]
        t = tok.decode(sd["ids"][:int(sd["z_len"])])
        m = marks(t)
        m["words"] = len(t.split())
        for k, v in m.items():
            F[f"{p['family']}|{p['stream']}|{side}"][k].append(v)
        for k, v in m.items():
            F[f"all|all|{side}"][k].append(v)
json.dump({g: {k: avg(v) for k, v in d.items()} | {"n": len(d["words"])} for g, d in sorted(F.items())},
          open(OUT + "/F_train_form.json", "w"), indent=1)

# ── V and P ────────────────────────────────────────────────────────────────────────────────────────────────────────


def verbs(oc):
    a = (oc or {}).get("action")
    if isinstance(a, dict) and "bundle" in a:
        return [str(x[0]) for x in a["bundle"] if x]
    return re.findall(r"\b([A-Z][A-Z0-9_]{2,})\s*\(", (oc or {}).get("action_text") or "")


V = {}
peng = {}
for fam in FAMS:
    V[fam] = {}
    for arm, pat in ARMS.items():
        vc, calls, imp_pre, imp_post, nfirst = Counter(), 0, [], [], []
        for path in sorted(glob.glob(pat.format(f=fam) + "/*__s*.jsonl")):
            L = [json.loads(l) for l in open(path) if l.strip()]
            pid, s = os.path.basename(path)[:-6].rsplit("__s", 1)
            nodes = {}
            sup = next((x for x in L if x.get("type") == "supplied"), None)
            if sup:
                nodes[sup["node"]["id"]] = sup["node"]
            inc_obj = None
            first = None
            prec = []
            for x in L:
                if x.get("type") != "decision":
                    continue
                oc = x.get("outcome") or {}
                n = x.get("node") if isinstance(x.get("node"), dict) else None
                if oc.get("kind") == "solve" and n is not None:
                    calls += 1
                    vs = verbs(oc)
                    for v in set(vs):
                        vc[v] += 1
                    res = n.get("result") or {}
                    fe = bool(res.get("feasible"))
                    if fe and x.get("incumbent") == n["id"] and res.get("objective") is not None:
                        o = float(res["objective"])
                        if inc_obj is not None and inc_obj != 0:
                            (imp_post if first is not None else imp_pre).append(abs(o - inc_obj) / abs(inc_obj))
                        inc_obj = o
                    if fe and first is None:
                        first = oc.get("call")
                    if pid == "T1pub_Peng_ACBC":
                        prec.append({"call": oc.get("call"), "feas": fe, "verbs": vs,
                                     "viol": [c["name"] for c in res.get("constraints") or []
                                              if c.get("margin") is not None and float(c["margin"]) < 0],
                                     "nosettle": any(c.get("name") == "Ts" and float(c.get("margin") or 0) <= -1e5
                                                     for c in res.get("constraints") or []),
                                     "think": (x.get("reply") or {}).get("think_tokens")})
                elif pid == "T1pub_Peng_ACBC":
                    prec.append({"call": oc.get("call"), "kind": oc.get("kind"), "reason": str(oc.get("reason") or "")[:80],
                                 "think": (x.get("reply") or {}).get("think_tokens")})
            nfirst.append(first)
            if pid == "T1pub_Peng_ACBC":
                peng[f"{arm}|s{s}"] = prec
        V[fam][arm] = {"solves": calls, "verb_share": {v: round(c / calls, 3) for v, c in vc.most_common(12)},
                       "raise_rel_improvement_post_mean": avg(imp_post), "raise_rel_improvement_post_median":
                       (sorted(imp_post)[len(imp_post) // 2] if imp_post else None), "raises_post": len(imp_post),
                       "raise_rel_improvement_pre_mean": avg(imp_pre), "raises_pre": len(imp_pre)}
json.dump(V, open(OUT + "/V_verbs_raise.json", "w"), indent=1)

P = {}
for k, recs in sorted(peng.items()):
    S = [r for r in recs if "feas" in r]
    vc = Counter(v for r in S for v in r["viol"])
    vb = Counter(v for r in S for v in set(r["verbs"]))
    P[k] = {"decisions": len(recs), "solves": len(S), "first_feasible_call": next((r["call"] for r in S if r["feas"]), None),
            "feasible_calls": sum(1 for r in S if r["feas"]), "no_settle_calls": sum(1 for r in S if r["nosettle"]),
            "viol_calls": dict(vc.most_common()), "verb_calls": dict(vb.most_common()),
            "edits_mean": avg([len(r["verbs"]) for r in S]), "think_mean": avg([r["think"] for r in recs]),
            "other": [(r.get("call"), r.get("kind"), r.get("reason")) for r in recs if "feas" not in r],
            "first10": [(r["call"], int(r["feas"]), int(r["nosettle"]), ",".join(sorted(set(r["verbs"]))), len(r["verbs"]),
                         "|".join(r["viol"])) for r in S[:10]]}
json.dump(P, open(OUT + "/P_peng.json", "w"), indent=1)
print("done")

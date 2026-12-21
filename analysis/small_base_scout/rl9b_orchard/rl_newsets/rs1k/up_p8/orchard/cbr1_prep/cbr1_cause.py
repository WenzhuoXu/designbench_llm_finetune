"""CBR1_CAUSE readout (coordinator 12-21): stored records only, CPU. Writes JSON into OUT.
usage: python cbr1_cause.py OUT
A  per-update trainer metrics (train_gpg.log) and the recomputed per-row advantages (impl_cbr1 adv.dopt_fcr1_advantages
   with each update's logged S = adv_ref / adv_mult): per-cell share of the token-weighted |A| w_row the actor saw.
B  T3|improve sessions: G+ / D, gate, new-class moves (installed / material / offset vs the start incumbent), start
   origin (fixed pool, seeded archive, run-made archive), zero-contrast groups.
C  held-out T3 episodes, cbr1g7 vs fcr1g17.
D  held-out T2pub episodes: think length, budget ends, edit sizes, stop timing, q curve.
E  think-budget ends: training per cell and window turn; held-out per family, T1pub per circuit."""
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict

W = "/project/community/wxu2/dopt_b1_9b"
RUN = W + "/cbr1"
sys.path.insert(0, W + "/impl_cbr1")
from dopt_rl import adv as ADV                      # noqa: E402  (numpy only)

EV = {"cbr1": (W + "/cbr1_eval/meas/runs/sft", "cbr1_qwen35_9b_g7"),
      "fcr1": (W + "/fcr1_eval/meas/runs/sft", "fcr1_qwen35_9b_g17")}
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
EPS = 1e-9
CELLS = ["T3|improve", "T3|repair", "T4|improve", "T4|repair", "T1pub|repair"]
K_OF = {"T3|improve": 4, "T1pub|repair": 1, "T4|improve": 3, "T3|repair": 1, "T4|repair": 1}
ALL_TURNS = frozenset({"T3|improve"})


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


def mean_se(v):
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    if not v:
        return None, None, 0
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, None, len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)), len(v)


def q(v, p):
    v = sorted(float(x) for x in v)
    if not v:
        return None
    return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def verb(t):
    return re.split(r"[\(\[]", t or "")[0].strip()


# ── A1. trainer log ───────────────────────────────────────────────────────────────────────────────────────────────
KEYS = re.compile(r"(?:^|\s)((?:cbr1|fcr1|exr1|dopt|dopt_pool|actor|g|response_length)/[^:\s]+):([-0-9.eE+naninf]+)")
steps = {}
with open(RUN + "/logs/train_gpg.log", errors="replace") as f:
    for line in f:
        m = re.search(r"step:(\d+) - ", line)
        if not m or "fcr1/groups" not in line:
            continue
        steps[int(m.group(1))] = {k: float(v) for k, v in KEYS.findall(line)}
json.dump(steps, open(OUT + "/A_metrics.json", "w"), indent=0)
prog = load(RUN + "/progress.jsonl")
A1 = {}
for s in sorted(steps):
    d = steps[s]
    A1[s] = {"adv_ref": d.get("dopt/adv_ref"), "rows_trained": d.get("dopt/rows_trained"),
             "grad_norm": d.get("actor/grad_norm"), "resp_len": d.get("response_length/mean"),
             "inj_rows": d.get("exr1/injected_rows")}
    for c in CELLS:
        A1[s][c] = {k: d.get(f"{p}/{c}") for k, p in (("mult", "dopt/adv_mult"), ("range", "dopt/adv_range"),
                                                       ("clip", "dopt/adv_clipfrac"), ("abs_a_ret", "g/abs_a_ret"),
                                                       ("rows", "g/rows"), ("groups", "fcr1/groups"),
                                                       ("active", "fcr1/groups_active"), ("Gp", "fcr1/Gp_mean"),
                                                       ("Gp_pos", "fcr1/Gp_pos_frac"), ("D", "fcr1/D_mean"),
                                                       ("draws", "dopt_pool/draws"), ("arch", "dopt_pool/draws/arch:"),
                                                       ("replay", "dopt_pool/draws/replay:"))}
        A1[s][c]["arch"] = d.get(f"dopt_pool/draws/arch:{c}")
        A1[s][c]["replay"] = d.get(f"dopt_pool/draws/replay:{c}")
A1["progress"] = [{k: p.get(k) for k in ("step", "progress", "by_family", "think_budget", "rows")} for p in prog]
json.dump(A1, open(OUT + "/A_steps.json", "w"), indent=1)

# ── origins of the starts ─────────────────────────────────────────────────────────────────────────────────────────
fixed_ids = set()
for l in open(W + "/pool_pkb1/pool.jsonl"):
    try:
        fixed_ids.add(json.loads(l)["prefix_id"])
    except Exception:
        pass
seed_ids = set()
for l in open(W + "/cbr1_prep/arch_seed/arch_seed.jsonl"):
    try:
        seed_ids.add(json.loads(l)["prefix_id"])
    except Exception:
        pass


def origin(pfx):
    return "fixed" if pfx in fixed_ids else ("arch_seed" if pfx in seed_ids else "arch_run")


# ── A2 / B. sessions and rows ─────────────────────────────────────────────────────────────────────────────────────
sess = []
rows_by_step = defaultdict(list)
for dp in sorted(glob.glob(RUN + "/rollouts_gpg/step*/defer/*.json")):
    step = int(re.search(r"step(\d+)", dp).group(1))
    uid, s = os.path.basename(dp)[:-5].rsplit("__s", 1)
    try:
        d = json.load(open(dp))
    except Exception:
        continue
    se = d.get("session") or {}
    d0 = d.get("d0") or {}
    fam = se.get("family_id") or se.get("family")
    cell = f"{fam}|{'improve' if 'pk' in d0 else 'repair'}"
    n_dec = int((d.get("rei") or {}).get("n_dec") or 0)
    r = {"step": step, "uid": uid, "sess": int(s), "cell": cell, "pid": se.get("problem_id"), "n_dec": n_dec,
         "Gp": d0.get("Gp"), "D": d0.get("D"), "pv": d0.get("pv"), "pfx": se.get("from_prefix"),
         "origin": origin(se.get("from_prefix")), "cls_end": se.get("cls_end"), "s_P": se.get("s_P")}
    pk = d0.get("pk") or {}
    r.update({"I0": pk.get("I0"), "I_end": pk.get("I_end"), "B_end": pk.get("B_end"),
              "classes_end": pk.get("classes_end"), "fin_missing": pk.get("fin_missing")})
    L = load(se["log"]) if se.get("log") and os.path.exists(se["log"]) else []
    dec = [x for x in L if x.get("type") == "decision"]
    win = dec[-n_dec:] if n_dec else []
    pre = dec[:-n_dec] if n_dec else dec
    r["turns"] = []
    for j, x in enumerate(win):
        rp = x.get("reply") or {}
        oc = x.get("outcome") if isinstance(x.get("outcome"), dict) else {}
        r["turns"].append({"j": j, "kind": oc.get("kind"), "think_end": rp.get("think_end"),
                           "think_tokens": rp.get("think_tokens"), "answer_tokens": rp.get("answer_tokens"),
                           "verb": verb(oc.get("action_text") or (x.get("parsed") or {}).get("action_text"))})
    if cell == "T3|improve" and L:
        sup = next((x for x in L if x.get("type") == "supplied"), None)
        nodes = {}
        if sup and isinstance(sup.get("node"), dict):
            nodes[sup["node"]["id"]] = sup["node"]
        for x in dec:
            if isinstance(x.get("node"), dict):
                nodes[x["node"]["id"]] = x["node"]
        inc0 = pre[-1].get("incumbent") if pre else (0 if sup else None)
        d_inc0 = nodes[inc0]["design"] if inc0 in nodes else None
        C0 = class_key(d_inc0) if d_inc0 else None
        wn = [x["node"] for x in win if isinstance(x.get("node"), dict)]
        root = wn[0]["id"] if wn else None
        lin = set()
        for n in wn:
            if n["id"] == root or n.get("parent") in lin:
                lin.add(n["id"])
        moves = []
        for n in wn:
            if C0 and class_key(n["design"]) != C0:
                moves.append({"sig": sig(n["design"], d_inc0), "feas": bool((n.get("result") or {}).get("feasible")),
                              "lin": n["id"] in lin})
        foot = L[-1] if L[-1].get("type") == "footer" else {}
        raw0 = (nodes[inc0].get("result") or {}).get("objective") if inc0 in nodes else None
        r.update({"gate": bool(wn and C0 and class_key(wn[0]["design"]) != C0), "moves": moves,
                  "raw0": raw0, "raw_end": foot.get("incumbent_objective"),
                  "first_verb": win[0].get("outcome", {}).get("action_text", "")[:80]
                  if win and isinstance(win[0].get("outcome"), dict) else None,
                  "stop_early": n_dec < 4})
    sess.append(r)
    for t in r["turns"]:
        rows_by_step[step].append({"uid": uid, "sess": int(s), "j": t["j"], "family_id": fam,
                                   "phase0": cell.split("|")[1], "pv": r["pv"] if t["j"] == 0 else None,
                                   "Gp": r["Gp"] if t["j"] == 0 else None, "D": r["D"] if t["j"] == 0 else None,
                                   "kind": t["kind"], "think_end": t["think_end"], "think_tokens": t["think_tokens"],
                                   "_tok": float(t["think_tokens"] or 0) + float(t["answer_tokens"] or 0),
                                   "_cell": cell, "_gp": r["Gp"], "_origin": r["origin"]})
with open(OUT + "/B_sessions.jsonl", "w") as f:
    for r in sess:
        f.write(json.dumps(r) + "\n")

# A2. recomputed advantages per update with the logged S
A2 = {}
tot = defaultdict(lambda: defaultdict(float))
t3_pos = defaultdict(float)
for s in sorted(rows_by_step):
    rows = rows_by_step[s]
    d = steps.get(s, {})
    ref = d.get("dopt/adv_ref")
    S = {c: ref / d[f"dopt/adv_mult/{c}"] for c in CELLS if ref and d.get(f"dopt/adv_mult/{c}")}
    a, ranges, _v, w = ADV.dopt_fcr1_advantages(rows, K_OF, S, gain=1.0, all_turns=ALL_TURNS)
    per = defaultdict(lambda: defaultdict(float))
    for i, r in enumerate(rows):
        c = r["_cell"]
        per[c]["rows"] += 1
        if abs(a[i]) > EPS:
            per[c]["trained_rows"] += 1
            per[c]["abs_aw"] += abs(a[i]) * w[i]
            per[c]["abs_aw_tok"] += abs(a[i]) * w[i] * r["_tok"]
            per[c]["tok"] += r["_tok"]
            if c == "T3|improve":
                gp = float(r["_gp"] or 0)
                band = "Gp=0" if gp <= EPS else ("0<Gp<.01" if gp < .01 else ("<.05" if gp < .05 else ">=.05"))
                t3_pos[band] += abs(a[i]) * w[i] * r["_tok"]
                t3_pos["origin:" + r["_origin"]] += abs(a[i]) * w[i] * r["_tok"]
    ssum = sum(v["abs_aw_tok"] for v in per.values()) or 1.0
    A2[s] = {"S": S, "ref": ref, "ranges_recomputed": ranges,
             "cells": {c: dict(v, share_tok=v["abs_aw_tok"] / ssum) for c, v in per.items()}}
    for c, v in per.items():
        for k, x in v.items():
            tot[c][k] += x
gs = sum(v["abs_aw_tok"] for v in tot.values()) or 1.0
A2["all"] = {c: dict(v, share_tok=v["abs_aw_tok"] / gs, mean_abs_aw=v["abs_aw"] / max(1, v["trained_rows"]))
             for c, v in tot.items()}
t3s = sum(v for k, v in t3_pos.items() if not k.startswith("origin")) or 1.0
A2["T3_weight_by_Gp_band"] = {k: v / t3s for k, v in t3_pos.items()}
json.dump(A2, open(OUT + "/A_adv_recomputed.json", "w"), indent=1)

# B. T3|improve summaries
t3 = [r for r in sess if r["cell"] == "T3|improve" and "gate" in r]
grp = defaultdict(list)
for r in t3:
    grp[(r["step"], r["uid"])].append(r)
zc = sum(1 for rr in grp.values() if len(rr) < 2 or (max(float(x["Gp"] or 0) for x in rr) - min(float(x["Gp"] or 0)
                                                      for x in rr) <= EPS and max(float(x["D"] or 0) for x in rr)
                                                      - min(float(x["D"] or 0) for x in rr) <= EPS))
Bs = {"sessions": len(t3), "groups": len(grp), "zero_contrast_groups": zc}
gpv = [float(r["Gp"]) for r in t3 if float(r["Gp"] or 0) > EPS]
Bs["Gp_pos"] = {"n": len(gpv), "share": len(gpv) / max(1, len(t3)), "mean": mean_se(gpv),
                "q25": q(gpv, .25), "median": q(gpv, .5), "q75": q(gpv, .75), "q90": q(gpv, .9), "max": max(gpv or [0]),
                "n_lt_01": sum(1 for x in gpv if x < .01), "n_ge_05": sum(1 for x in gpv if x >= .05)}
Bs["D_neg"] = {"n": sum(1 for r in t3 if float(r["D"] or 0) < -EPS), "mean": mean_se([r["D"] for r in t3
                                                                                      if float(r["D"] or 0) < -EPS])}
Bs["gate_share"] = sum(1 for r in t3 if r["gate"]) / max(1, len(t3))
Bs["n_dec"] = {k: sum(1 for r in t3 if r["n_dec"] == k) for k in range(0, 6)}
by_o = defaultdict(list)
for r in t3:
    by_o[r["origin"]].append(r)
Bs["by_origin"] = {}
for o, rr in by_o.items():
    g = defaultdict(list)
    for r in rr:
        g[(r["step"], r["uid"])].append(r)
    Bs["by_origin"][o] = {
        "sessions": len(rr), "groups": len(g), "gate_share": sum(1 for r in rr if r["gate"]) / len(rr),
        "Gp_pos": sum(1 for r in rr if float(r["Gp"] or 0) > EPS), "Gp_mean": mean_se([r["Gp"] for r in rr]),
        "Gp_ge_05": sum(1 for r in rr if float(r["Gp"] or 0) >= .05),
        "D_neg": sum(1 for r in rr if float(r["D"] or 0) < -EPS), "start_cls": dict(
            (k, sum(1 for r in rr if r.get("cls_end") == k)) for k in ("feas", "post")),
        "zero_contrast_groups": sum(1 for x in g.values() if len(x) < 2 or len({(round(float(y["Gp"] or 0), 9),
                                                                                round(float(y["D"] or 0), 9))
                                                                               for y in x}) == 1),
        "raw_end_over_raw0": mean_se([r["raw_end"] / r["raw0"] for r in rr if r.get("raw_end") and r.get("raw0")])}
sigc = defaultdict(lambda: defaultdict(int))
for r in t3:
    paid = "paid" if float(r["Gp"] or 0) > EPS else "unpaid"
    for m in r["moves"]:
        if m["lin"]:
            sigc[paid]["".join("IMO"[i] if m["sig"][i] else "-" for i in range(3)) + ("|F" if m["feas"] else "|x")] += 1
Bs["new_class_moves_by_sig"] = {k: dict(v) for k, v in sigc.items()}
Bs["by_step"] = {}
for st in sorted({r["step"] for r in t3}):
    rr = [r for r in t3 if r["step"] == st]
    Bs["by_step"][st] = {"sessions": len(rr), "gate_share": sum(1 for r in rr if r["gate"]) / len(rr),
                         "Gp_pos": sum(1 for r in rr if float(r["Gp"] or 0) > EPS),
                         "Gp_mean": mean_se([r["Gp"] for r in rr])[0],
                         "D_neg": sum(1 for r in rr if float(r["D"] or 0) < -EPS),
                         "moves_lin_per_sess": sum(sum(1 for m in r["moves"] if m["lin"]) for r in rr) / len(rr),
                         "origin": {o: sum(1 for r in rr if r["origin"] == o) for o in ("fixed", "arch_seed", "arch_run")}}
fv = defaultdict(int)
for r in t3:
    v = verb(r["first_verb"] or "")
    fv[v] += 1
Bs["first_verbs"] = dict(fv)
json.dump(Bs, open(OUT + "/B_t3.json", "w"), indent=1, default=str)


# ── C. held-out T3 ────────────────────────────────────────────────────────────────────────────────────────────────
def witness(rec):
    out = {}
    for k, v in (rec.get("witnesses_private") or {}).items():
        if isinstance(v, dict):
            for kk in ("objective", "mass", "raw", "value"):
                if isinstance(v.get(kk), (int, float)):
                    out[k] = float(v[kk])
                    break
    return out


recs = {json.loads(l)["problem_id"]: json.loads(l) for l in open(W + "/rs1_prep/heldout/T3.jsonl")}
wit = {p: witness(r) for p, r in recs.items()}
C = []
for arm, (base, name) in EV.items():
    for p in sorted(glob.glob(f"{base}/episodes_T3/{name}/*.jsonl")):
        L = load(p)
        pid, s = os.path.basename(p)[:-6].rsplit("__s", 1)
        d0 = recs[pid]["design0"]
        sup = next((x for x in L if x.get("type") == "supplied"), None)
        dec = [x for x in L if x.get("type") == "decision"]
        nodes = {}
        if sup and isinstance(sup.get("node"), dict):
            nodes[sup["node"]["id"]] = sup["node"]
        for x in dec:
            if isinstance(x.get("node"), dict):
                nodes[x["node"]["id"]] = x["node"]
        feas = [n["call"] for n in nodes.values() if (n.get("result") or {}).get("feasible") and n.get("call") is not None]
        cf = min(feas) if feas else None
        best, bd, inc_cls, inc_ch = None, None, None, 0
        post_new, post_new_feas, sigs = 0, 0, defaultdict(int)
        for n in sorted(nodes.values(), key=lambda n: n.get("call") or 0):
            res = n.get("result") or {}
            ck = class_key(n["design"])
            par = nodes.get(n.get("parent"))
            if cf is not None and (n.get("call") or 0) > cf and par is not None and class_key(par["design"]) != ck:
                post_new += 1
                post_new_feas += int(bool(res.get("feasible")))
                sg = sig(n["design"], par["design"])
                sigs["".join("IMO"[i] if sg[i] else "-" for i in range(3))] += 1
            if res.get("feasible") and (best is None or res["objective"] < best):
                if inc_cls is not None and ck != inc_cls:
                    inc_ch += 1
                best, bd, inc_cls = res["objective"], n["design"], ck
        tt = [(x.get("reply") or {}) for x in dec]
        foot = L[-1] if L and L[-1].get("type") == "footer" else {}
        endsig = sig(bd, d0) if bd else None
        C.append({"arm": arm, "pid": pid, "seed": int(s), "first_feas": cf, "post_class_moves": post_new,
                  "post_class_moves_feas": post_new_feas, "sigs": dict(sigs), "inc_class_changes": inc_ch,
                  "end_mass": best, "end_over_better": (best / wit[pid]["better"]) if best and wit[pid].get("better")
                  else None, "end_sig_vs_d0": endsig, "end_cls_d0": bool(bd and class_key(bd) == class_key(d0)),
                  "S_B": (foot.get("score") or {}).get("S_B"), "calls": (foot.get("ledger") or {}).get("calls_used"),
                  "think_mean": mean_se([t.get("think_tokens") for t in tt])[0],
                  "budget": sum(1 for t in tt if t.get("think_end") == "budget"), "decisions": len(dec),
                  "verbs": dict((v, sum(1 for x in dec if verb((x.get("outcome") or {}).get("action_text")
                                                               if isinstance(x.get("outcome"), dict) else "") == v))
                                for v in {verb((x.get("outcome") or {}).get("action_text")
                                               if isinstance(x.get("outcome"), dict) else "") for x in dec})})
with open(OUT + "/C_t3_heldout.jsonl", "w") as f:
    for r in C:
        f.write(json.dumps(r) + "\n")
Cs = {}
for arm in EV:
    sel = [r for r in C if r["arm"] == arm]
    sg = defaultdict(int)
    for r in sel:
        for k, v in r["sigs"].items():
            sg[k] += v
    vb = defaultdict(int)
    for r in sel:
        for k, v in r["verbs"].items():
            vb[k] += v
    Cs[arm] = {"episodes": len(sel), "post_class_moves": mean_se([r["post_class_moves"] for r in sel]),
               "post_class_moves_feas": mean_se([r["post_class_moves_feas"] for r in sel]),
               "inc_class_changes": mean_se([r["inc_class_changes"] for r in sel]),
               "episodes_inc_change": sum(1 for r in sel if r["inc_class_changes"] > 0),
               "end_over_better": mean_se([r["end_over_better"] for r in sel]),
               "end_cls_d0": sum(1 for r in sel if r["end_cls_d0"]),
               "end_sig_vs_d0": dict((k, sum(1 for r in sel if r["end_sig_vs_d0"] and
                                             "".join("IMO"[i] if r["end_sig_vs_d0"][i] else "-" for i in range(3)) == k))
                                     for k in {"".join("IMO"[i] if r["end_sig_vs_d0"][i] else "-" for i in range(3))
                                               for r in sel if r["end_sig_vs_d0"]}),
               "move_sigs": dict(sg), "verbs": dict(vb), "first_feas": mean_se([r["first_feas"] for r in sel]),
               "think_mean": mean_se([r["think_mean"] for r in sel]),
               "budget_share": sum(r["budget"] for r in sel) / max(1, sum(r["decisions"] for r in sel))}
pair = defaultdict(dict)
for r in C:
    pair[(r["pid"], r["seed"])][r["arm"]] = r
for k in ("post_class_moves", "post_class_moves_feas", "inc_class_changes", "end_over_better"):
    byp = defaultdict(list)
    for (pid, s), d in pair.items():
        if "cbr1" in d and "fcr1" in d and d["cbr1"][k] is not None and d["fcr1"][k] is not None:
            byp[pid].append(d["cbr1"][k] - d["fcr1"][k])
    Cs[f"diff_{k}"] = mean_se([sum(v) / len(v) for v in byp.values()])
fc = [f for f in glob.glob(RUN + "/fin_cache_t3/*") if os.path.basename(f) in recs]
Cs["heldout_problems_in_fin_cache"] = len(fc)
json.dump(Cs, open(OUT + "/C_t3_summary.json", "w"), indent=1)


# ── D. held-out T2pub ─────────────────────────────────────────────────────────────────────────────────────────────
def nums(t):
    return [float(x) for x in re.findall(r"(?<![A-Za-z_])-?\d+\.\d+(?:[eE]-?\d+)?|(?<![A-Za-z_\d])-?\d+(?:[eE]-?\d+)", t or "")]


Dm = []
for arm, (base, name) in EV.items():
    for p in sorted(glob.glob(f"{base}/episodes_T2pub/{name}/*.jsonl")):
        L = load(p)
        pid, s = os.path.basename(p)[:-6].rsplit("__s", 1)
        dec = [x for x in L if x.get("type") == "decision"]
        foot = L[-1] if L and L[-1].get("type") == "footer" else {}
        sc = foot.get("score") or {}
        qq = sc.get("q") or []
        vb, mag, bsz, kinds = defaultdict(int), defaultdict(list), [], defaultdict(int)
        improv_calls = []
        best = None
        for x in dec:
            oc = x.get("outcome") if isinstance(x.get("outcome"), dict) else {}
            kinds[oc.get("kind")] += 1
            at = oc.get("action_text") or ""
            parts = re.findall(r"[A-Z_]+\([^\)]*\)", at) or [at]
            bsz.append(len(parts))
            for pt in parts:
                v = verb(pt)
                vb[v] += 1
                ns = nums(pt)
                if ns:
                    mag[v].append(abs(ns[-1]))
            n = x.get("node") if isinstance(x.get("node"), dict) else None
            if n and (n.get("result") or {}).get("feasible") and n["result"].get("objective") is not None:
                if best is None or n["result"]["objective"] < best:
                    best = n["result"]["objective"]
                    improv_calls.append(n.get("call"))
        tt = [(x.get("reply") or {}) for x in dec]
        Dm.append({"arm": arm, "pid": pid, "seed": int(s), "S_B": sc.get("S_B"), "S_20": sc.get("S_20"),
                   "q_B": sc.get("q_B"), "q_20": sc.get("q_20"), "q10": qq[10] if len(qq) > 10 else None,
                   "q30": qq[30] if len(qq) > 30 else None, "calls": (foot.get("ledger") or {}).get("calls_used"),
                   "stopped": foot.get("stopped"), "decisions": len(dec), "kinds": dict(kinds),
                   "think_mean": mean_se([t.get("think_tokens") for t in tt])[0],
                   "think_med": q([t.get("think_tokens") or 0 for t in tt], .5),
                   "budget": sum(1 for t in tt if t.get("think_end") == "budget"),
                   "forced": sum(1 for t in tt if t.get("forced_close")),
                   "answer_mean": mean_se([t.get("answer_tokens") for t in tt])[0],
                   "bundle_mean": mean_se(bsz)[0], "verbs": dict(vb),
                   "mag_med": {v: q(m, .5) for v, m in mag.items()},
                   "n_improv": len(improv_calls), "last_improv": improv_calls[-1] if improv_calls else None,
                   "improv_after20": sum(1 for c in improv_calls if c and c > 20)})
with open(OUT + "/D_t2pub_heldout.jsonl", "w") as f:
    for r in Dm:
        f.write(json.dumps(r) + "\n")
Ds = {}
for arm in EV:
    sel = [r for r in Dm if r["arm"] == arm]
    vb, mg = defaultdict(int), defaultdict(list)
    for r in sel:
        for k, v in r["verbs"].items():
            vb[k] += v
        for k, v in r["mag_med"].items():
            if v is not None:
                mg[k].append(v)
    kd = defaultdict(int)
    for r in sel:
        for k, v in r["kinds"].items():
            kd[str(k)] += v
    Ds[arm] = {k: mean_se([r[k] for r in sel]) for k in ("S_B", "S_20", "q_B", "q_20", "q10", "q30", "calls",
                                                         "decisions", "think_mean", "think_med", "budget", "forced",
                                                         "answer_mean", "bundle_mean", "n_improv", "last_improv",
                                                         "improv_after20")}
    Ds[arm]["verbs"] = dict(vb)
    Ds[arm]["mag_med_of_episode_medians"] = {k: q(v, .5) for k, v in mg.items()}
    Ds[arm]["kinds"] = dict(kd)
    Ds[arm]["stopped"] = sum(1 for r in sel if r["stopped"])
pr = defaultdict(dict)
for r in Dm:
    pr[(r["pid"], r["seed"])][r["arm"]] = r
for k in ("S_B", "S_20", "q_B", "q_20", "q10", "q30", "think_mean", "budget", "bundle_mean", "n_improv",
          "improv_after20", "answer_mean"):
    byp = defaultdict(list)
    for (pid, s), d in pr.items():
        if "cbr1" in d and "fcr1" in d and d["cbr1"][k] is not None and d["fcr1"][k] is not None:
            byp[pid].append(d["cbr1"][k] - d["fcr1"][k])
    Ds[f"diff_{k}"] = mean_se([sum(v) / len(v) for v in byp.values()])
json.dump(Ds, open(OUT + "/D_t2pub_summary.json", "w"), indent=1)

# ── E. think budget ───────────────────────────────────────────────────────────────────────────────────────────────
E = {"train": {}, "heldout": {}}
tb = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0]))
for r in sess:
    for t in r["turns"]:
        for key in (f"{r['cell']}|j{min(t['j'], 3)}", f"{r['cell']}|all"):
            x = tb[r["step"]][key]
            x[0] += 1
            x[1] += int(t["think_end"] == "budget")
            x[2] += float(t["think_tokens"] or 0)
for st in sorted(tb):
    E["train"][st] = {k: {"rows": v[0], "budget": v[1], "share": v[1] / max(1, v[0]), "think_mean": v[2] / max(1, v[0])}
                      for k, v in sorted(tb[st].items())}
tot_b = sum(v[1] for st in tb for k, v in tb[st].items() if k.endswith("|all"))
E["train_budget_rows_by_cell"] = {c: sum(tb[st][f"{c}|all"][1] for st in tb) for c in CELLS}
E["train_budget_rows_total"] = tot_b
E["train_rows_by_cell"] = {c: sum(tb[st][f"{c}|all"][0] for st in tb) for c in CELLS}
for fam in ("T1pub", "T3", "T4", "T2pub"):
    for arm, (base, name) in EV.items():
        per_p = defaultdict(lambda: [0, 0, 0.0])
        bypos = defaultdict(lambda: [0, 0])
        after = defaultdict(int)
        for p in sorted(glob.glob(f"{base}/episodes_{fam}/{name}/*.jsonl")):
            L = load(p)
            pid = os.path.basename(p)[:-6].rsplit("__s", 1)[0]
            dec = [x for x in L if x.get("type") == "decision"]
            for i, x in enumerate(dec):
                rp = x.get("reply") or {}
                b = rp.get("think_end") == "budget"
                per_p[pid][0] += 1
                per_p[pid][1] += int(b)
                per_p[pid][2] += float(rp.get("think_tokens") or 0)
                pos = "d0" if i == 0 else ("d1-9" if i < 10 else ("d10-24" if i < 25 else "d25+"))
                bypos[pos][0] += 1
                bypos[pos][1] += int(b)
                if b:
                    oc = x.get("outcome") if isinstance(x.get("outcome"), dict) else {}
                    after[str(oc.get("kind"))] += 1
        n = sum(v[0] for v in per_p.values())
        E["heldout"][f"{fam}|{arm}"] = {
            "decisions": n, "budget": sum(v[1] for v in per_p.values()),
            "share": sum(v[1] for v in per_p.values()) / max(1, n),
            "think_mean": sum(v[2] for v in per_p.values()) / max(1, n),
            "by_problem": {p: {"dec": v[0], "budget": v[1], "think_mean": v[2] / max(1, v[0])} for p, v in per_p.items()},
            "by_position": {k: {"dec": v[0], "share": v[1] / max(1, v[0])} for k, v in bypos.items()},
            "outcome_of_budget_turns": dict(after)}
json.dump(E, open(OUT + "/E_think.json", "w"), indent=1)

# T1pub held-out: CFCC episodes verbs and feasibility, both arms
T1 = {}
for arm, (base, name) in EV.items():
    for p in sorted(glob.glob(f"{base}/episodes_T1pub/{name}/*.jsonl")):
        L = load(p)
        pid, s = os.path.basename(p)[:-6].rsplit("__s", 1)
        dec = [x for x in L if x.get("type") == "decision"]
        foot = L[-1] if L and L[-1].get("type") == "footer" else {}
        ff = None
        vb = defaultdict(int)
        for x in dec:
            oc = x.get("outcome") if isinstance(x.get("outcome"), dict) else {}
            vb[verb(oc.get("action_text"))] += 1
            n = x.get("node") if isinstance(x.get("node"), dict) else None
            if ff is None and n and (n.get("result") or {}).get("feasible"):
                ff = n.get("call")
        tt = [(x.get("reply") or {}) for x in dec]
        T1[f"{arm}|{pid}|{s}"] = {"S_B": (foot.get("score") or {}).get("S_B"), "first_feas": ff, "decisions": len(dec),
                                  "budget": sum(1 for t in tt if t.get("think_end") == "budget"),
                                  "think_mean": mean_se([t.get("think_tokens") for t in tt])[0], "verbs": dict(vb)}
json.dump(T1, open(OUT + "/E_t1pub_episodes.json", "w"), indent=1)
print("done", len(sess), "sessions;", len(t3), "T3|improve;", len(C), "T3 ep;", len(Dm), "T2pub ep;", len(T1), "T1pub ep")

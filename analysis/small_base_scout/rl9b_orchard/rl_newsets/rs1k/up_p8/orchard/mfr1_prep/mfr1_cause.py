"""MFR1_CAUSE readout (coordinator 12-21): stored records only, CPU. Writes JSON into OUT.
usage: python mfr1_cause.py OUT
A  per-update trainer metrics (train_gpg.log) and progress.jsonl.
B  sessions (rollouts_gpg defer + session logs): per-turn kind, think, pre-feasibility flag; T3|improve G+ / D, moves.
C  recomputed per-row advantages (impl_mfr1 adv.dopt_mfr1_advantages, each update's logged S = adv_ref / adv_mult):
   nonzero shares, |A| w token shares per cell, x-term vs u-term, what positive and negative rows were.
D  T4 training rows: pre-feasibility decisions (kind, think) and the advantage they got, per update.
E  think-budget rows per update by cell and by pre / post feasibility.
F  held-out T3 (mfr1g7 vs fcr1g17) and T4 (mfr1g7, fcr1g17, cbr1g7, cs3): first feasibility, pre-feasibility decisions,
   refusal reasons."""
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict

W = "/project/community/wxu2/dopt_b1_9b"
RUN = W + "/mfr1"
sys.path.insert(0, W + "/impl_mfr1")
from dopt_rl import adv as ADV                      # noqa: E402  (numpy only)

EV = {"mfr1": W + "/mfr1_eval/meas/runs/sft/episodes_{f}/mfr1_qwen35_9b_g7",
      "fcr1": W + "/fcr1_eval/meas/runs/sft/episodes_{f}/fcr1_qwen35_9b_g17",
      "cbr1": W + "/cbr1_eval/meas/runs/sft/episodes_{f}/cbr1_qwen35_9b_g7",
      "cs3": W + "/rs1_prep/start_ref/cs3/{f}"}
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
EPS = 1e-9
CELLS = ["T3|improve", "T3|repair", "T4|improve", "T4|repair", "T1pub|repair"]
K_OF = {"T3|improve": int(json.load(open(RUN + "/k_table_mfr1.json"))["K"]["T3|improve"]), "T1pub|repair": 1,
        "T4|improve": 3, "T3|repair": 1, "T4|repair": 1}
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


def oc_of(x):
    return x.get("outcome") if isinstance(x.get("outcome"), dict) else {}


def reason_cat(r):
    r = str(r or "").lower()
    for k, pat in (("parent", r"parent|no design #|does not exist|unknown design"), ("parse", r"parse|grammar|syntax|format"),
                   ("bounds", r"bound|range|outside|limit|exceed|must be|invalid value"),
                   ("unknown_elem", r"unknown|no such|not found|index"), ("duplicate", r"duplicate|already|same|no change|unchanged")):
        if re.search(pat, r):
            return k
    return "other" if r else "none"


# ── A. trainer log + progress ─────────────────────────────────────────────────────────────────────────────────────
KEYS = re.compile(r"(?:^|\s)((?:mfr1|fcr1|dopt|dopt_pool|actor|g|response_length)/[^:\s]+):([-0-9.eE+naninf]+)")
steps = {}
with open(RUN + "/logs/train_gpg.log", errors="replace") as f:
    for line in f:
        m = re.search(r"step:(\d+) - ", line)
        if not m or "mfr1/members" not in line:
            continue
        steps[int(m.group(1))] = {k: float(v) for k, v in KEYS.findall(line)}
json.dump(steps, open(OUT + "/A_metrics.json", "w"), indent=0)
prog = load(RUN + "/progress.jsonl")
json.dump(prog, open(OUT + "/A_progress.json", "w"), indent=1)

# ── start origins ─────────────────────────────────────────────────────────────────────────────────────────────────
fixed_ids, seed_ids = set(), set()
for path, s in ((W + "/pool_pkb1/pool.jsonl", fixed_ids), (W + "/mfr1_prep/arch_seed/arch_seed.jsonl", seed_ids)):
    for l in open(path):
        try:
            s.add(json.loads(l)["prefix_id"])
        except Exception:
            pass


def origin(pfx):
    return "fixed" if pfx in fixed_ids else ("arch_seed" if pfx in seed_ids else "arch_run")


# ── B. sessions and rows ──────────────────────────────────────────────────────────────────────────────────────────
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
    pk = d0.get("pk") or {}
    r = {"step": step, "uid": uid, "sess": int(s), "cell": cell, "pid": se.get("problem_id"), "n_dec": n_dec,
         "Gp": d0.get("Gp"), "D": d0.get("D"), "pv": d0.get("pv"), "pfx": se.get("from_prefix"),
         "origin": origin(se.get("from_prefix")), "cls_end": se.get("cls_end"), "s_P": se.get("s_P"),
         "c_last_G": pk.get("c_last_G"), "c_drop": pk.get("c_drop"), "fin_missing": pk.get("fin_missing"),
         "feasible_end": (d.get("rei") or {}).get("feasible_end")}
    L = load(se["log"]) if se.get("log") and os.path.exists(se["log"]) else []
    sup = next((x for x in L if x.get("type") == "supplied"), None)
    dec = [x for x in L if x.get("type") == "decision"]
    nodes = {}
    if sup and isinstance(sup.get("node"), dict):
        nodes[sup["node"]["id"]] = sup["node"]
    feas_before = []                                       # any feasible design before decision i
    fz = any((n.get("result") or {}).get("feasible") for n in nodes.values())
    last_call = max([n.get("call") or 0 for n in nodes.values()] or [0])
    calls = []
    for x in dec:
        feas_before.append(fz)
        if isinstance(x.get("node"), dict):
            nodes[x["node"]["id"]] = x["node"]
            fz = fz or bool((x["node"].get("result") or {}).get("feasible"))
        c = oc_of(x).get("call")
        if c is not None:
            last_call = int(c)
        calls.append(last_call)
    k0 = len(dec) - n_dec if n_dec else len(dec)
    win = dec[k0:] if n_dec else []
    r["turns"] = []
    for j, x in enumerate(win):
        rp = x.get("reply") or {}
        oc = oc_of(x)
        r["turns"].append({"j": j, "kind": oc.get("kind"), "reason": str(oc.get("reason") or "")[:160],
                           "think_end": rp.get("think_end"), "think_tokens": rp.get("think_tokens"),
                           "answer_tokens": rp.get("answer_tokens"), "forced": bool(rp.get("forced_close")),
                           "verb": verb(oc.get("action_text") or (x.get("parsed") or {}).get("action_text")),
                           "pre_feas": not feas_before[k0 + j], "c_abs": calls[k0 + j]})
    if cell == "T3|improve" and L:
        pre = dec[:k0]
        inc0 = pre[-1].get("incumbent") if pre else (0 if sup else None)
        d_inc0 = nodes[inc0]["design"] if inc0 in nodes else None
        C0 = class_key(d_inc0) if d_inc0 else None
        wn = [x["node"] for x in win if isinstance(x.get("node"), dict)]
        root = wn[0]["id"] if wn else None
        lin = set()
        for n in wn:
            if n["id"] == root or n.get("parent") in lin:
                lin.add(n["id"])
        r["moves"] = [{"sig": sig(n["design"], d_inc0), "feas": bool((n.get("result") or {}).get("feasible")),
                       "lin": n["id"] in lin} for n in wn if C0 and class_key(n["design"]) != C0]
        r["gate"] = bool(wn and C0 and class_key(wn[0]["design"]) != C0)
    sess.append(r)
    for t in r["turns"]:
        rows_by_step[step].append({"uid": uid, "sess": int(s), "j": t["j"], "family_id": fam,
                                   "phase0": cell.split("|")[1], "pv": r["pv"], "Gp": r["Gp"], "D": r["D"],
                                   "pk": pk, "kind": t["kind"], "think_end": t["think_end"],
                                   "think_tokens": t["think_tokens"], "c_abs": t["c_abs"],
                                   "_tok": float(t["think_tokens"] or 0) + float(t["answer_tokens"] or 0),
                                   "_cell": cell, "_r": r, "_t": t})
with open(OUT + "/B_sessions.jsonl", "w") as f:
    for r in sess:
        f.write(json.dumps(r) + "\n")

# ── C. recomputed advantages ──────────────────────────────────────────────────────────────────────────────────────
C = {"by_step": {}}
tot = defaultdict(lambda: defaultdict(float))
pos_desc = defaultdict(lambda: defaultdict(float))     # what positive / negative A rows were, token-weighted |A| w
t3_band = defaultdict(float)
t3_traj = defaultdict(lambda: defaultdict(float))
signal = defaultdict(list)                             # fixed-pool T3|improve valid members' G+ per update, per group
for s in sorted(rows_by_step):
    if s not in steps:
        continue                                           # update 8 has rollouts but no logged update
    rows = rows_by_step[s]
    d = steps[s]
    ref = d.get("dopt/adv_ref")
    S = {c: ref / d[f"dopt/adv_mult/{c}"] for c in CELLS if ref and d.get(f"dopt/adv_mult/{c}")}
    st = {}
    a, ranges, _v, w = ADV.dopt_mfr1_advantages(rows, K_OF, S, gain=1.0, stats=st, all_turns=ALL_TURNS)
    per = defaultdict(lambda: defaultdict(float))
    for i, r in enumerate(rows):
        c, t, rr = r["_cell"], r["_t"], r["_r"]
        per[c]["rows"] += 1
        bad = not ADV.txr1_valid(t["kind"], t["think_end"], t["think_tokens"])
        long_ = float(t["think_tokens"] or 0) > ADV.L_SOFT
        if abs(a[i]) > EPS:
            x = abs(a[i]) * w[i] * r["_tok"]
            per[c]["trained_rows"] += 1
            per[c]["abs_aw_tok"] += x
            per[c]["pos_rows" if a[i] > 0 else "neg_rows"] += 1
            tag = ("refused" if t["kind"] == "refused" else ("budget" if str(t["think_end"]) == "budget" else
                   ("invalid" if bad else ("long>6400" if long_ else "valid"))))
            ph = "pre" if t["pre_feas"] else "post"
            pos_desc[c][f"{'+' if a[i] > 0 else '-'}|{tag}|{ph}|rows"] += 1
            pos_desc[c][f"{'+' if a[i] > 0 else '-'}|{tag}|{ph}|w"] += x
            if c == "T3|improve":
                gp = float(rr["Gp"] or 0)
                band = "Gp=0" if gp <= EPS else ("0<Gp<.01" if gp < .01 else ("<.05" if gp < .05 else ">=.05"))
                t3_band[f"{'+' if a[i] > 0 else '-'}|{band}"] += x
                t3_band[f"origin:{rr['origin']}"] += x
                for m in rr.get("moves") or []:
                    if m["lin"]:
                        t3_traj[f"{'+' if a[i] > 0 else '-'}"][sigs(m["sig"]) + ("|F" if m["feas"] else "|x")] += x
                t3_traj["verbs" + ("+" if a[i] > 0 else "-")][t["verb"]] += x
    for r in rows:
        if r["_cell"] == "T3|improve" and r["j"] == 0 and r["_r"]["origin"] == "fixed":
            signal[(s, r["uid"])].append(float(r["Gp"] or 0) if r["_r"]["pv"] else None)
    ssum = sum(v["abs_aw_tok"] for v in per.values()) or 1.0
    C["by_step"][s] = {"S": S, "ref": ref, "ranges_recomputed": ranges, "ranges_logged":
                       {c: d.get(f"dopt/adv_range/{c}") for c in CELLS}, "stats": st,
                       "cells": {c: dict(v, share_tok=v["abs_aw_tok"] / ssum) for c, v in per.items()}}
    for c, v in per.items():
        for k, x in v.items():
            tot[c][k] += x
gs = sum(v["abs_aw_tok"] for v in tot.values()) or 1.0
C["all"] = {c: dict(v, share_tok=v["abs_aw_tok"] / gs, nonzero_share=v["trained_rows"] / max(1, v["rows"]))
            for c, v in tot.items()}
C["desc"] = {c: dict(v) for c, v in pos_desc.items()}
t3s = sum(v for k, v in t3_band.items() if not k.startswith("origin")) or 1.0
C["T3_weight_by_band"] = {k: v / t3s for k, v in t3_band.items()}
C["T3_moves_weight"] = {k: dict(v) for k, v in t3_traj.items()}
sig_step = defaultdict(list)
for (s, uid), g in signal.items():
    g = [x for x in g if x is not None]
    if g:
        sig_step[s].append(sum(g) / len(g))
C["T3_fixed_Gp_by_step"] = {s: mean_se(v) for s, v in sorted(sig_step.items())}
json.dump(C, open(OUT + "/C_adv.json", "w"), indent=1)

# ── D / E. per update: T4 pre-feasibility rows, think-budget rows by cell and phase ───────────────────────────────
E = {}
for s in sorted(rows_by_step):
    e = defaultdict(lambda: [0, 0, 0.0])
    for r in rows_by_step[s]:
        t = r["_t"]
        for key in (r["_cell"], f"{r['_cell']}|{'pre' if t['pre_feas'] else 'post'}", "all"):
            x = e[key]
            x[0] += 1
            x[1] += int(str(t["think_end"]) == "budget")
            x[2] += float(t["think_tokens"] or 0)
    E[s] = {k: {"rows": v[0], "budget": v[1], "share": v[1] / max(1, v[0]), "think_mean": v[2] / max(1, v[0])}
            for k, v in sorted(e.items())}
D = {}
for s in sorted(rows_by_step):
    for r in rows_by_step[s]:
        if not r["_cell"].startswith("T4"):
            continue
        t = r["_t"]
        key = f"{s}|{r['_cell']}|{'pre' if t['pre_feas'] else 'post'}"
        x = D.setdefault(key, defaultdict(int))
        x["rows"] += 1
        x[f"kind:{t['kind']}"] += 1
        x["budget"] += int(str(t["think_end"]) == "budget")
        x["long>6400"] += int(float(t["think_tokens"] or 0) > ADV.L_SOFT)
        if t["kind"] == "refused":
            x[f"reason:{reason_cat(t['reason'])}"] += 1
D = {k: dict(v) for k, v in D.items()}
json.dump({"E_think": E, "D_t4": D}, open(OUT + "/DE_rows.json", "w"), indent=1)


# ── F. held-out T3 and T4 ─────────────────────────────────────────────────────────────────────────────────────────
def episode(p):
    L = load(p)
    pid, s = os.path.basename(p)[:-6].rsplit("__s", 1)
    sup = next((x for x in L if x.get("type") == "supplied"), None)
    dec = [x for x in L if x.get("type") == "decision"]
    nodes = {}
    if sup and isinstance(sup.get("node"), dict):
        nodes[sup["node"]["id"]] = sup["node"]
    fz = any((n.get("result") or {}).get("feasible") for n in nodes.values())
    start_feas = fz
    pre = []
    for x in dec:
        if not fz:
            oc = oc_of(x)
            rp = x.get("reply") or {}
            pre.append({"kind": oc.get("kind"), "reason": str(oc.get("reason") or "")[:200],
                        "budget": str(rp.get("think_end")) == "budget", "think": rp.get("think_tokens"),
                        "answer": rp.get("answer_tokens"), "verb": verb(oc.get("action_text") or
                                                                        (x.get("parsed") or {}).get("action_text"))})
        if isinstance(x.get("node"), dict):
            nodes[x["node"]["id"]] = x["node"]
            fz = fz or bool((x["node"].get("result") or {}).get("feasible"))
    feas = [n["call"] for n in nodes.values() if (n.get("result") or {}).get("feasible") and n.get("call") is not None]
    foot = L[-1] if L and L[-1].get("type") == "footer" else {}
    return {"pid": pid, "seed": int(s), "start_feas": start_feas, "first_feas_call": min(feas) if feas else None,
            "pre": pre, "n_dec": len(dec), "S_B": (foot.get("score") or {}).get("S_B"), "nodes": nodes, "dec": dec}


F = {}
for fam in ("T4", "T3"):
    for arm, pat in EV.items():
        eps = [episode(p) for p in sorted(glob.glob(pat.format(f=fam) + "/*.jsonl"))]
        if not eps:
            continue
        rep = [e for e in eps if not e["start_feas"]]
        pre = [x for e in rep for x in e["pre"]]
        rc = defaultdict(int)
        ex = defaultdict(list)
        for x in pre:
            if x["kind"] == "refused":
                k = reason_cat(x["reason"])
                rc[k] += 1
                if len(ex[k]) < 4:
                    ex[k].append(x["reason"])
        vb = defaultdict(int)
        for x in pre:
            vb[x["verb"]] += 1
        F[f"{fam}|{arm}"] = {
            "episodes": len(eps), "repair_start": len(rep),
            "never_feasible": sum(1 for e in rep if e["first_feas_call"] is None),
            "first_feas_call": mean_se([e["first_feas_call"] for e in rep if e["first_feas_call"] is not None]),
            "pre_decisions_per_repair_ep": mean_se([len(e["pre"]) for e in rep]),
            "pre_decisions": len(pre), "pre_refused": sum(1 for x in pre if x["kind"] == "refused"),
            "pre_budget": sum(1 for x in pre if x["budget"]), "pre_think_mean": mean_se([x["think"] for x in pre])[0],
            "pre_answer_mean": mean_se([x["answer"] for x in pre])[0], "refusal_reasons": dict(rc),
            "refusal_examples": dict(ex), "pre_verbs": dict(vb),
            "by_episode": {f"{e['pid']}|{e['seed']}": {"first_feas": e["first_feas_call"], "pre": len(e["pre"]),
                                                     "pre_refused": sum(1 for x in e["pre"] if x["kind"] == "refused"),
                                                     "pre_budget": sum(1 for x in e["pre"] if x["budget"]),
                                                     "S_B": e["S_B"]} for e in rep}}
json.dump(F, open(OUT + "/F_heldout.json", "w"), indent=1)
print("done", len(sess), "sessions;", sum(len(v) for v in rows_by_step.values()), "rows;", len(F), "held-out arms")

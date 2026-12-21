"""FCR1_CAUSE readout (coordinator 12-21): stored records only, CPU. Writes JSON + TSV into OUT.
usage: python3 fcr1_cause.py OUT"""
import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict

W = "/project/community/wxu2/dopt_b1_9b"
RUN = W + "/fcr1"
EV_F = W + "/fcr1_eval/meas/runs/sft"
EV_P = W + "/pkb1_eval/meas/runs/sft"
ARM = {"fcr1": "fcr1_qwen35_9b_g17", "pkb1g18": "pkb1_qwen35_9b_g18"}
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)


def class_key(design):
    inst = [int(v) for v in design.get("installed") or []]
    mats = [m if i else "-" for m, i in zip(design.get("mat") or [], inst)]
    return hashlib.sha1(json.dumps([inst, mats, design.get("offset")], sort_keys=True).encode()).hexdigest()[:16]


def mean_se(v):
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    if not v:
        return None, None, 0
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, None, len(v)
    s = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))
    return m, s, len(v)


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# ── A. per-step metrics from the trainer log ──────────────────────────────────────────────────────────────────────
KEYS = re.compile(r"(?:^|\s)((?:fcr1|exr1|dopt|dopt_pool|actor)/[^:\s]+|critic/advantages/[a-z]+):([-0-9.eE+naninf]+)")
steps = {}
with open(RUN + "/logs/train_gpg.log", errors="replace") as f:
    for line in f:
        m = re.search(r"step:(\d+) - ", line)
        if not m or "fcr1/groups" not in line:
            continue
        d = {k: float(v) for k, v in KEYS.findall(line)}
        steps[int(m.group(1))] = d
json.dump(steps, open(OUT + "/A_metrics.json", "w"), indent=0)
cells = ["T3|improve", "T3|repair", "T4|improve", "T4|repair", "T1pub|repair"]
with open(OUT + "/A_metrics.tsv", "w") as f:
    cols = ["step", "rows_total", "rows_trained", "signal_frac", "inj_rows"]
    for c in cells:
        cols += [f"groups:{c}", f"active:{c}", f"mult:{c}", f"range:{c}", f"Gp:{c}", f"Gp+:{c}", f"D:{c}",
                 f"draws:{c}", f"replay:{c}"]
    f.write("\t".join(cols) + "\n")
    for s in sorted(steps):
        d = steps[s]
        row = [s, d.get("dopt/rows_total"), d.get("dopt/rows_trained"), d.get("dopt/signal_frac"),
               d.get("exr1/injected_rows")]
        for c in cells:
            row += [d.get(f"fcr1/groups/{c}"), d.get(f"fcr1/groups_active/{c}"), d.get(f"dopt/adv_mult/{c}"),
                    d.get(f"dopt/adv_range/{c}"), d.get(f"fcr1/Gp_mean/{c}"), d.get(f"fcr1/Gp_pos_frac/{c}"),
                    d.get(f"fcr1/D_mean/{c}"), d.get(f"dopt_pool/draws/{c}"), d.get(f"dopt_pool/draws/replay:{c}")]
        f.write("\t".join("" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x)) for x in row) + "\n")


# ── B. training sessions ──────────────────────────────────────────────────────────────────────────────────────────
def fin_obj(pid, key):
    p = f"{RUN}/fin_cache_t3/{pid}/{hashlib.sha1(str(key).encode()).hexdigest()[:24]}.json"
    try:
        o = json.load(open(p))
    except Exception:
        return None, None
    return o.get("objective"), o.get("raw")


sess_rows = []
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
    r = {"step": step, "uid": uid, "sess": int(s), "cell": cell, "pid": se.get("problem_id"),
         "n_dec": (d.get("rei") or {}).get("n_dec"), "Gp": d0.get("Gp"), "D": d0.get("D"), "pv": d0.get("pv"),
         "feas_end": (d.get("rei") or {}).get("feasible_end"), "cls_end": se.get("cls_end"),
         "from_prefix": se.get("from_prefix")}
    pk = d0.get("pk") or {}
    r.update({"I0": pk.get("I0"), "I_end": pk.get("I_end"), "B_end": pk.get("B_end"),
              "classes_end": pk.get("classes_end"), "fin_missing": pk.get("fin_missing")})
    if cell == "T3|improve" and se.get("log") and os.path.exists(se["log"]):
        L = load(se["log"])
        dec = [x for x in L if x.get("type") == "decision"]
        sup = next((x for x in L if x.get("type") == "supplied"), None)
        nodes = {}
        if sup and isinstance(sup.get("node"), dict):
            nodes[sup["node"]["id"]] = sup["node"]
        for x in dec:
            if isinstance(x.get("node"), dict):
                nodes[x["node"]["id"]] = x["node"]
        k = int(r["n_dec"] or 0)
        win = dec[-k:] if k else []
        pre = dec[:-k] if k else dec
        inc0 = pre[-1].get("incumbent") if pre else (0 if sup else None)
        root = None
        if win and isinstance(win[0].get("outcome"), dict) and win[0]["outcome"].get("kind") == "solve":
            root = win[0]["outcome"].get("node")
        wn = [x["node"] for x in win if isinstance(x.get("node"), dict)]
        C0 = class_key(nodes[inc0]["design"]) if inc0 in nodes else None
        lin = set()
        for n in wn:
            if n["id"] == root or n.get("parent") in lin:
                lin.add(n["id"])
        n_new = sum(1 for n in wn if class_key(n["design"]) != C0)
        n_new_feas = sum(1 for n in wn if class_key(n["design"]) != C0 and (n.get("result") or {}).get("feasible"))
        # new-class finishes vs their raw, and vs the start incumbent's min(raw, m0)
        fins = []
        for n in wn:
            if n["id"] in lin and class_key(n["design"]) != C0 and (n.get("result") or {}).get("feasible"):
                ob, raw = fin_obj(r["pid"], n["key"])
                fins.append({"raw": (n.get("result") or {}).get("objective"), "fin": ob})
        m0, raw0 = (fin_obj(r["pid"], nodes[inc0]["key"]) if inc0 in nodes else (None, None))
        raw0 = (nodes[inc0].get("result") or {}).get("objective") if inc0 in nodes else None
        foot = L[-1] if L and L[-1].get("type") == "footer" else {}
        inc_end = foot.get("incumbent")
        r["raw_end"] = foot.get("incumbent_objective")
        r["end_new_class"] = bool(inc_end in nodes and C0 is not None and class_key(nodes[inc_end]["design"]) != C0)
        r["end_in_lineage"] = inc_end in lin
        if inc_end in nodes and r["end_new_class"]:
            r["fin_end"], _ = fin_obj(r["pid"], nodes[inc_end]["key"])
        r.update({"gate": (root is not None and root in nodes and C0 is not None
                           and class_key(nodes[root]["design"]) != C0),
                  "root": root is not None, "n_new": n_new, "n_new_feas": n_new_feas, "n_win": len(wn),
                  "fins": fins, "m0": m0, "raw0": raw0,
                  "root_feas": bool(root in nodes and (nodes[root].get("result") or {}).get("feasible")),
                  "first_verb": (win[0].get("outcome") or {}).get("action_text", "")[:60]
                  if win and isinstance(win[0].get("outcome"), dict) else None})
    sess_rows.append(r)
with open(OUT + "/B_sessions.jsonl", "w") as f:
    for r in sess_rows:
        f.write(json.dumps(r) + "\n")

# B summaries: groups, zero-contrast, trained rows per cell and step
EPS = 1e-9
grp = defaultdict(list)
for r in sess_rows:
    grp[(r["step"], r["cell"], r["uid"])].append(r)
B = defaultdict(lambda: defaultdict(float))
for (step, cell, uid), rr in grp.items():
    b = B[(step, cell)]
    b["groups"] += 1
    b["sessions"] += len(rr)
    rows_gen = sum(int(x["n_dec"] or 0) for x in rr)
    b["rows_gen"] += rows_gen
    trained = rows_gen if cell == "T1pub|repair" else len(rr)
    b["rows_trainable"] += trained
    gp = [float(x["Gp"] or 0) for x in rr]
    dd = [float(x["D"] or 0) for x in rr]
    zc = (max(gp) - min(gp) <= EPS and max(dd) - min(dd) <= EPS) or len(rr) < 2
    b["zero_contrast_groups"] += int(zc)
    if not zc:
        b["rows_kept"] += trained
        b["active_groups"] += 1
    b["gp_pos_sess"] += sum(1 for x in gp if x > EPS)
    b["d_neg_sess"] += sum(1 for x in dd if x < -EPS)
with open(OUT + "/B_signal.tsv", "w") as f:
    f.write("step\tcell\tgroups\tzero_contrast\tsessions\trows_gen\trows_trainable\trows_kept\tgp_pos\td_neg\n")
    for (step, cell) in sorted(B):
        b = B[(step, cell)]
        f.write(f"{step}\t{cell}\t{b['groups']:.0f}\t{b['zero_contrast_groups']:.0f}\t{b['sessions']:.0f}\t"
                f"{b['rows_gen']:.0f}\t{b['rows_trainable']:.0f}\t{b['rows_kept']:.0f}\t{b['gp_pos_sess']:.0f}\t"
                f"{b['d_neg_sess']:.0f}\n")
tot = defaultdict(lambda: defaultdict(float))
for (step, cell), b in B.items():
    for k, v in b.items():
        tot[cell][k] += v
json.dump({c: dict(v) for c, v in tot.items()}, open(OUT + "/B_signal_total.json", "w"), indent=1)

# T3|improve gate summary per step and over all
t3 = [r for r in sess_rows if r["cell"] == "T3|improve" and "gate" in r]
summ = {}
for key, sel in [("all", t3)] + [(f"step{s:02d}", [r for r in t3 if r["step"] == s]) for s in sorted(steps)]:
    if not sel:
        continue
    g = [r for r in sel if r["gate"]]
    ng = [r for r in sel if not r["gate"]]
    ret = lambda r: float(r["Gp"] or 0) + float(r["D"] or 0)
    summ[key] = {
        "sessions": len(sel), "gate_open": len(g), "gate_share": len(g) / len(sel),
        "any_new_class_node": sum(1 for r in sel if r["n_new"] > 0),
        "any_new_class_feasible": sum(1 for r in sel if r["n_new_feas"] > 0),
        "Gp_pos_gate": sum(1 for r in g if float(r["Gp"] or 0) > EPS),
        "Gp_pos_nogate": sum(1 for r in ng if float(r["Gp"] or 0) > EPS),
        "D_neg_gate": sum(1 for r in g if float(r["D"] or 0) < -EPS),
        "D_neg_nogate": sum(1 for r in ng if float(r["D"] or 0) < -EPS),
        "ret_gate": mean_se([ret(r) for r in g]), "ret_nogate": mean_se([ret(r) for r in ng]),
        "Gp_gate": mean_se([r["Gp"] for r in g]), "D_gate": mean_se([r["D"] for r in g]),
        "D_nogate": mean_se([r["D"] for r in ng]),
        "root_feas_gate": sum(1 for r in g if r["root_feas"]),
    }
# finishes of new-class feasible lineage designs: fin / raw, and vs the start's min(raw0, m0)
fr, beat, nfin, nconv = [], 0, 0, 0
for r in t3:
    for x in r["fins"]:
        nfin += 1
        if x["fin"] is not None and x["raw"]:
            nconv += 1
            fr.append(x["fin"] / x["raw"])
            b0 = min(v for v in (r["raw0"], r["m0"]) if v is not None)
            beat += int(x["fin"] < b0 * (1 - 2e-4))
m0r = [r["m0"] / r["raw0"] for r in t3 if r["m0"] and r["raw0"]]
summ["finishes"] = {"new_class_feasible_lineage_designs": nfin, "finish_converged": nconv,
                    "fin_over_raw": mean_se(fr), "fin_lt_raw_share": (sum(1 for x in fr if x < 1) / len(fr)) if fr else None,
                    "fin_beats_start_B0": beat, "m0_over_raw0": mean_se(m0r),
                    "m0_lt_raw0_share": (sum(1 for x in m0r if x < 1) / len(m0r)) if m0r else None}
# D < 0 sessions: did the raw end incumbent improve on the start's raw mass?
dn = [r for r in t3 if float(r["D"] or 0) < -EPS]
summ["D_neg"] = {"sessions": len(dn), "gate": sum(1 for r in dn if r["gate"]),
                 "end_new_class": sum(1 for r in dn if r.get("end_new_class")),
                 "raw_end_below_raw0": sum(1 for r in dn if r.get("raw_end") and r.get("raw0")
                                           and r["raw_end"] < r["raw0"] * (1 - 2e-4)),
                 "raw_end_over_raw0": mean_se([r["raw_end"] / r["raw0"] for r in dn if r.get("raw_end") and r.get("raw0")]),
                 "D": mean_se([r["D"] for r in dn])}
en = [r for r in t3 if r.get("end_new_class") and r.get("end_in_lineage")]
summ["end_in_new_class"] = {
    "sessions": len(en),
    "raw_end_below_raw0": sum(1 for r in en if r.get("raw_end") and r.get("raw0") and r["raw_end"] < r["raw0"] * (1 - 2e-4)),
    "fin_end_over_raw_end": mean_se([r["fin_end"] / r["raw_end"] for r in en if r.get("fin_end") and r.get("raw_end")]),
    "fin_end_gt_raw_end": sum(1 for r in en if r.get("fin_end") and r.get("raw_end") and r["fin_end"] > r["raw_end"]),
    "fin_end_missing": sum(1 for r in en if not r.get("fin_end")),
    "D_neg": sum(1 for r in en if float(r["D"] or 0) < -EPS),
    "D_neg_with_raw_gain": sum(1 for r in en if float(r["D"] or 0) < -EPS and r.get("raw_end") and r.get("raw0")
                               and r["raw_end"] < r["raw0"] * (1 - 2e-4))}
summ["first_verbs_gate"] = defaultdict(int)
for r in t3:
    if r["gate"] and r["first_verb"]:
        summ["first_verbs_gate"][r["first_verb"].split("(")[0].split("[")[0]] += 1
fc = defaultdict(int)
for r in t3:
    if r["first_verb"]:
        fc[r["first_verb"].split("(")[0].split("[")[0]] += 1
summ["first_verbs_all"] = dict(fc)
json.dump(summ, open(OUT + "/B_t3_gate.json", "w"), indent=1, default=lambda o: dict(o))

# fin cache over the run: objective vs raw
fo = []
for p in glob.glob(RUN + "/fin_cache_t3/*/*.json"):
    try:
        o = json.load(open(p))
    except Exception:
        continue
    if o.get("objective") is not None and o.get("raw"):
        fo.append((o["objective"] / o["raw"], (o["objective"] / o["end"]) if o.get("end") else None,
                   (o["end"] / o["raw"]) if o.get("end") else None))
    else:
        fo.append(None)
conv = [x for x in fo if x is not None]
srt = sorted(x[0] for x in conv)
json.dump({"entries": len(fo), "converged": len(conv), "fin_over_raw": mean_se([x[0] for x in conv]),
           "fin_over_raw_median": srt[len(srt) // 2] if srt else None,
           "fmt_over_end": mean_se([x[1] for x in conv if x[1]]), "end_over_raw": mean_se([x[2] for x in conv if x[2]]),
           "fmt_gt_1_02_end": sum(1 for x in conv if x[1] and x[1] > 1.02),
           "lt1": sum(1 for x in conv if x[0] < 1), "lt_0_98": sum(1 for x in conv if x[0] < 0.98),
           "gt1": sum(1 for x in conv if x[0] > 1), "gt_1_5": sum(1 for x in conv if x[0] > 1.5)},
          open(OUT + "/B_fincache.json", "w"), indent=1)


# ── C. held-out T3 episodes ───────────────────────────────────────────────────────────────────────────────────────
def witness_masses(rec):
    out = {}
    for k, v in (rec.get("witnesses_private") or {}).items():
        if isinstance(v, dict):
            for kk in ("objective", "mass", "raw", "value"):
                if isinstance(v.get(kk), (int, float)):
                    out[k] = float(v[kk])
                    break
            if k not in out and isinstance(v.get("result"), dict) and isinstance(v["result"].get("objective"), (int, float)):
                out[k] = float(v["result"]["objective"])
    return out


recs = {json.loads(l)["problem_id"]: json.loads(l) for l in open(W + "/rs1_prep/heldout/T3.jsonl")}
wit = {p: witness_masses(r) for p, r in recs.items()}


def dsum(d):
    inst = [int(v) for v in d.get("installed") or []]
    mats = defaultdict(int)
    for m, i in zip(d.get("mat") or [], inst):
        if i:
            mats[m] += 1
    off = sum(1 for o in (d.get("offset") or []) if any(abs(float(t)) > 1e-9 for t in o))
    return {"installed": sum(inst), "mats": dict(mats), "offsets": off}


wcls = {}
for p, r in recs.items():
    wb = (r.get("witnesses_private") or {}).get("better") or {}
    wcls[p] = {"d0": class_key(r["design0"]), "better": class_key(wb["design"]) if wb.get("design") else None,
               "d0_sum": dsum(r["design0"]), "better_sum": dsum(wb["design"]) if wb.get("design") else None}
json.dump(wcls, open(OUT + "/C_witness_classes.json", "w"), indent=1)
wkeys = {p: {k: (list(v.keys()) if isinstance(v, dict) else type(v).__name__)
             for k, v in (r.get("witnesses_private") or {}).items()} for p, r in list(recs.items())[:1]}
C = []
for arm, base in (("fcr1", EV_F), ("pkb1g18", EV_P)):
    for p in sorted(glob.glob(f"{base}/episodes_T3/{ARM[arm]}/*.jsonl")):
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
        feas_calls = [n["call"] for n in nodes.values() if (n.get("result") or {}).get("feasible")]
        c_first = min(feas_calls) if feas_calls else None
        inc_cls, inc_changes, best, best_call, best_design = None, 0, None, None, None
        post_new, post_new_feas, post_props, post_new_inc = 0, 0, 0, 0
        cls_seen = set()
        for n in sorted(nodes.values(), key=lambda n: n.get("call") or 0):
            res = n.get("result") or {}
            ck = class_key(n["design"])
            par = nodes.get(n.get("parent"))
            if c_first is not None and (n.get("call") or 0) > c_first:
                post_props += 1
                if par is not None and class_key(par["design"]) != ck:
                    post_new += 1
                    if res.get("feasible"):
                        post_new_feas += 1
            if res.get("feasible") and (best is None or res["objective"] < best):
                if inc_cls is not None and ck != inc_cls:
                    inc_changes += 1
                best, best_call, inc_cls, best_design = res["objective"], n.get("call"), ck, n["design"]
            cls_seen.add(ck)
        foot = L[-1] if L and L[-1].get("type") == "footer" else {}
        C.append({"arm": arm, "pid": pid, "seed": int(s), "first_feas": c_first, "post_props": post_props,
                  "post_class_moves": post_new, "post_class_moves_feas": post_new_feas,
                  "incumbent_class_changes": inc_changes, "end_mass": best, "end_call": best_call,
                  "classes": len(cls_seen), "wit": wit.get(pid), "S_B": (foot.get("score") or {}).get("S_B"),
                  "end_cls_is_d0": inc_cls == wcls[pid]["d0"], "end_cls_is_better": inc_cls == wcls[pid]["better"],
                  "end_sum": dsum(best_design) if best_design else None})
with open(OUT + "/C_t3_heldout.jsonl", "w") as f:
    for r in C:
        f.write(json.dumps(r) + "\n")
Cs = {"witness_keys_example": wkeys}
for arm in ARM:
    sel = [r for r in C if r["arm"] == arm]
    Cs[arm] = {"episodes": len(sel),
               "post_class_moves": mean_se([r["post_class_moves"] for r in sel]),
               "post_class_moves_feas": mean_se([r["post_class_moves_feas"] for r in sel]),
               "post_props": mean_se([r["post_props"] for r in sel]),
               "incumbent_class_changes": mean_se([r["incumbent_class_changes"] for r in sel]),
               "episodes_with_incumbent_class_change": sum(1 for r in sel if r["incumbent_class_changes"] > 0)}
    for wk in ("better", "ordinary"):
        v = [r["end_mass"] / r["wit"][wk] for r in sel if r["end_mass"] and r["wit"] and r["wit"].get(wk)]
        Cs[arm][f"end_over_{wk}"] = mean_se(v)
        Cs[arm][f"end_le_{wk}"] = sum(1 for x in v if x <= 1.0)
# paired differences by problem (mean over seeds, se over problems)
pair = defaultdict(dict)
for r in C:
    pair[(r["pid"], r["seed"])][r["arm"]] = r
for k in ("post_class_moves", "post_class_moves_feas", "incumbent_class_changes"):
    byp = defaultdict(list)
    for (pid, s), d in pair.items():
        if "fcr1" in d and "pkb1g18" in d:
            byp[pid].append(d["fcr1"][k] - d["pkb1g18"][k])
    Cs[f"diff_{k}"] = mean_se([sum(v) / len(v) for v in byp.values()])
byp = defaultdict(list)
for (pid, s), d in pair.items():
    if "fcr1" in d and "pkb1g18" in d and d["fcr1"]["end_mass"] and d["pkb1g18"]["end_mass"]:
        byp[pid].append(d["fcr1"]["end_mass"] / d["pkb1g18"]["end_mass"] - 1)
Cs["diff_end_mass_rel"] = mean_se([sum(v) / len(v) for v in byp.values()])
Cs["per_problem"] = {}
for pid in sorted(recs):
    Cs["per_problem"][pid] = {
        arm: {"end_over_better": [round(r["end_mass"] / r["wit"]["better"], 4) if r["end_mass"] and r["wit"] and
                                  r["wit"].get("better") else None for r in sorted(C, key=lambda r: r["seed"])
                                  if r["arm"] == arm and r["pid"] == pid],
              "post_class_moves": [r["post_class_moves"] for r in sorted(C, key=lambda r: r["seed"])
                                   if r["arm"] == arm and r["pid"] == pid],
              "inc_cls_changes": [r["incumbent_class_changes"] for r in sorted(C, key=lambda r: r["seed"])
                                  if r["arm"] == arm and r["pid"] == pid]}
        for arm in ARM}
    Cs["per_problem"][pid]["witness"] = wit.get(pid)
json.dump(Cs, open(OUT + "/C_t3_summary.json", "w"), indent=1)


# ── D. held-out T1pub: never / late feasible episodes ─────────────────────────────────────────────────────────────
def verb(t):
    return re.split(r"[\(\[]", t or "")[0].strip()


D = {}
for arm, base in (("fcr1", EV_F), ("pkb1g18", EV_P)):
    for p in sorted(glob.glob(f"{base}/episodes_T1pub/{ARM[arm]}/*.jsonl")):
        L = load(p)
        pid, s = os.path.basename(p)[:-6].rsplit("__s", 1)
        dec = [x for x in L if x.get("type") == "decision"]
        sup = next((x for x in L if x.get("type") == "supplied"), None)
        viol_count = defaultdict(int)
        verbs = defaultdict(int)
        first_feas = None
        last_viol, n_solve = None, 0
        traj = []
        nodes = [sup["node"]] if sup and isinstance(sup.get("node"), dict) else []
        nodes += [x["node"] for x in dec if isinstance(x.get("node"), dict)]
        for n in nodes:
            res = n.get("result") or {}
            v = [c["name"] for c in (res.get("constraints") or []) if (c.get("margin") or 0) < 0]
            if n.get("call"):
                n_solve += 1
                verbs[verb(n.get("action_text"))] += 1
                for c in v:
                    viol_count[c] += 1
            if res.get("feasible") and first_feas is None:
                first_feas = n.get("call")
            traj.append({"call": n.get("call"), "viol": v, "act": (n.get("action_text") or "")[:80],
                         "parent": n.get("parent"), "feas": bool(res.get("feasible"))})
            last_viol = v
        D[f"{arm}|{pid}|{s}"] = {"first_feas": first_feas, "n_solve": n_solve, "viol_count": dict(viol_count),
                                 "verbs": dict(verbs), "traj": traj}
json.dump(D, open(OUT + "/D_t1pub_heldout.json", "w"), indent=0)

# training T1pub|repair windows: specs violated at the window's start node, fixed by the window's end, verbs
TS = defaultdict(lambda: defaultdict(float))
TV = defaultdict(lambda: defaultdict(int))
circ = defaultdict(int)
for r in sess_rows:
    if r["cell"] != "T1pub|repair":
        continue
    se_log = None
    dp = f"{RUN}/rollouts_gpg/step{r['step']:05d}/{r['uid']}__s{r['sess']}.jsonl"
    if not os.path.exists(dp):
        continue
    L = load(dp)
    dec = [x for x in L if x.get("type") == "decision"]
    sup = next((x for x in L if x.get("type") == "supplied"), None)
    k = int(r["n_dec"] or 0)
    win, pre = (dec[-k:], dec[:-k]) if k else ([], dec)
    nodes = {}
    if sup and isinstance(sup.get("node"), dict):
        nodes[sup["node"]["id"]] = sup["node"]
    for x in dec:
        if isinstance(x.get("node"), dict):
            nodes[x["node"]["id"]] = x["node"]
    start = None
    if win and isinstance(win[0].get("outcome"), dict):
        start = nodes.get(win[0]["outcome"].get("parent"))
    if start is None:
        start = nodes.get(pre[-1]["node"]["id"]) if pre and isinstance(pre[-1].get("node"), dict) else (sup or {}).get("node")
    if not start:
        continue
    v0 = {c["name"] for c in ((start.get("result") or {}).get("constraints") or []) if (c.get("margin") or 0) < 0}
    wn = [x["node"] for x in win if isinstance(x.get("node"), dict)]
    crossed = any((n.get("result") or {}).get("feasible") for n in wn)
    circ[r["pid"]] += 1
    for c in v0:
        TS[c]["windows"] += 1
        TS[c]["crossed"] += int(crossed)
        TS[c]["fixed_any"] += int(any(c not in {q["name"] for q in ((n.get("result") or {}).get("constraints") or [])
                                              if (q.get("margin") or 0) < 0} for n in wn))
    TS[f"n_viol={len(v0)}"]["windows"] += 1
    TS[f"n_viol={len(v0)}"]["crossed"] += int(crossed)
    for n in wn:
        TV["crossed" if crossed else "not"][verb(n.get("action_text"))] += 1
json.dump({"by_spec": {k: dict(v) for k, v in TS.items()}, "verbs": {k: dict(v) for k, v in TV.items()},
           "circuits": dict(circ)}, open(OUT + "/D_t1pub_train.json", "w"), indent=1)
print("done", len(sess_rows), "sessions;", len(C), "T3 episodes;", len(D), "T1pub episodes")

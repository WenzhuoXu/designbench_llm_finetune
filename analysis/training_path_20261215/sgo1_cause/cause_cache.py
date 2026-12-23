"""SGO1_CAUSE items 1-3 from the stored rollout and teacher caches (CPU only; no model, no scoring).
cause_cache.py RUN STEP VARIANT(sgo1|sgo1L) SIGMA_PREV LAMBDA TOKENIZER OUT_JSON
The coefficients are rebuilt with the trainer's formulas (trainer_sgo.py of the run). The student's p_stop at think
positions is not stored (only the rollout log-prob of the sampled token), so the think Delta here is
  Delta' = (lpT - log(1 - pT)) - lpS,   the trainer's Delta minus the student's log(1 - pS) term."""
import json, math, os, sys
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoTokenizer
sys.path.insert(0, "/project/community/wxu2/dopt_b1_9b/impl_sgo1L")
from dopt_rl.sgo_forecast import forecast_char_spans

RUN, STEP, VAR, SIG_PREV, LAM, TOKP, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), sys.argv[6], sys.argv[7]
THINK_CAP, THINK_BUDGET, VOCAB_SHARED, U_BAD, BETA_KL, BETA_ANC, SIGMA_BETA = 6400, 8000, 248044, 0.20, 0.05, 0.50, 0.2
Z0, LMAX = 4000, 8000
INVALID = {"refused", "malformed", "unfinished"}
tok = AutoTokenizer.from_pretrained(TOKP)
STOP = tok.convert_tokens_to_ids("</think>")
EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
PIECE = {}
def piece(t):
    if t not in PIECE:
        PIECE[t] = tok.decode([int(t)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return PIECE[t]
def fam_of(fid):
    f = str(fid or "")
    return "T1pub" if f.startswith("T1pub") else ("T4" if f.startswith("T4") else ("T3" if f.startswith("T3") else ("T2pub" if f.startswith("T2pub") else f)))
def fc_mask(fam, ids):
    ps = [piece(t) for t in ids]
    text = "".join(ps)
    spans = forecast_char_spans(fam, text)
    m = [1] * len(ids)
    pos = 0
    for i, p in enumerate(ps):
        a, b = pos, pos + len(p); pos = b
        if spans and any(a < hi and b > lo for lo, hi in spans):
            m[i] = 0
    return m

g = torch.load(os.path.join(RUN, "rollout_cache", f"gpg_step{STEP}.pt"), weights_only=False)
TC = torch.load(os.path.join(RUN, "rollout_cache", f"teacher_step{STEP}.pt"), weights_only=False)
keys, rows_raw = g["keys"], g["rows"]
rows = []
for k, r in zip(keys, rows_raw):
    e = r["extra_fields"]; d = dict(e.get("dopt") or {})
    uid, sess, j = k.rsplit("_", 2)
    if d.get("defer") and "pv" not in d:
        try:
            res = json.load(open(d["defer"]))
            if int(d.get("j", 0)) == 0 and "d0" in res:
                d.update(res["d0"])
        except Exception as ex:
            d["defer_error"] = repr(ex)
    m = r["response_mask"].tolist()
    n = max([i for i, v in enumerate(m) if v] or [-1]) + 1
    rows.append({"key": k, "uid": uid, "sess": sess, "j": int(d.get("j", j)), "d": d, "ids": r["responses"].tolist()[:n],
                 "lpS": r["rollout_log_probs"].tolist()[:n], "n": n, "L": int(sum(m)), "pad": uid.startswith("pad")})
traj = defaultdict(list); anc = []
for i, r in enumerate(rows):
    if r["pad"]:
        continue
    if r["d"].get("kl_anchor"):
        anc.append(i)
    elif r["d"].get("sgo"):
        traj[(r["uid"], r["sess"])].append(i)
T = {}
for k, ix in traj.items():
    ix.sort(key=lambda i: rows[i]["j"])
    f = rows[ix[0]]
    if f["j"] != 0:
        continue
    d = f["d"]; sg = d.get("sgo") or {}
    budget_any = any(str(rows[i]["d"].get("think_end")) == "budget" for i in ix)
    fail_any = any(str(rows[i]["d"].get("kind")) in INVALID for i in ix)
    pv = bool(d.get("pv")); D = float(d.get("D") or 0.0) if pv else 0.0
    R = float(d.get("Gp") or 0.0) if pv else 0.0
    if budget_any or fail_any:
        R = 0.0
    tmax = max(int(rows[i]["d"].get("think_tokens") or 0) for i in ix)
    RT = float(sg["R_T"])
    if VAR == "sgo1":
        ufrac = 1.0 if (budget_any or fail_any or D < 0) else min(1.0, max(0.0, (tmax - THINK_CAP) / float(THINK_BUDGET - THINK_CAP)))
    else:
        ufrac = 1.0 if (budget_any or fail_any or D < 0) else 0.0
    T[k] = {"i": ix[0], "key": f["key"], "uid": k[0], "fam": fam_of(d.get("family_id")), "cell": sg.get("cell"), "R": R, "D": D, "pv": pv,
            "RT": RT, "budget_any": budget_any, "fail_any": fail_any, "bad0": str(d.get("kind")) in INVALID or D < 0,
            "win_clean": pv and R >= RT and D == 0 and not fail_any and not budget_any and tmax <= THINK_CAP,
            "ufrac": ufrac, "valued": pv or budget_any or fail_any, "think_end0": str(d.get("think_end")), "z0": int(d.get("think_tokens") or 0),
            "prefix_id": d.get("prefix_id")}
by_uid = defaultdict(list)
for k in T:
    by_uid[k[0]].append(k)
for u, ks in by_uid.items():
    for k in ks:
        oth = [T[m]["R"] for m in ks if m != k and T[m]["valued"]]
        t = T[k]
        t["g"] = 0.0 if not oth else min(1.0, max(0.0, (t["RT"] - float(np.mean(oth))) / t["RT"]))
        t["g_eff"] = 0.0 if t["budget_any"] else t["g"]
G = max(1, len(T))
# spans
Z = 0.0
for k, t in T.items():
    r = rows[t["i"]]; ids, n = r["ids"], r["n"]
    tc = next((p for p, x in enumerate(ids) if x == STOP), None)
    t["closed"] = tc is not None
    tc = n if tc is None else tc
    ans_end = n - 1 if (n > 0 and ids[n - 1] in EOS) else n
    fm_t = fc_mask(t["fam"], ids[:tc]); fm_a = fc_mask(t["fam"], ids[tc + 1:ans_end]) if tc + 1 < ans_end else []
    t["tc"], t["n"] = tc, n
    t["th"] = [p for p in range(min(tc, THINK_CAP)) if fm_t[p] and ids[p] < VOCAB_SHARED]
    t["an"] = [p for p in range(tc + 1, ans_end) if fm_a[p - tc - 1] and ids[p] < VOCAB_SHARED]
    if not t["budget_any"]:
        Z += len(t["th"]) + len(t["an"])
Z = max(Z, 1.0)
# Delta' pass 1
for k, t in T.items():
    o = TC.get(t["key"]); t["dth"], t["dan"] = [], []
    if t["g_eff"] <= 0 or not o or not o.get("ok"):
        continue
    r = rows[t["i"]]; lpT, psT, lpS = o["lp"], o["pstop"], r["lpS"]
    for p in t["th"]:
        if p >= len(lpT) or not math.isfinite(lpT[p]):
            continue
        pt = min(float(psT[p]), 1 - 1e-6)
        t["dth"].append((p, (lpT[p] - math.log1p(-pt)) - lpS[p]))
    for p in t["an"]:
        if p >= len(lpT) or not math.isfinite(lpT[p]):
            continue
        t["dan"].append((p, lpT[p] - lpS[p]))
b_f = {}
if VAR == "sgo1L":
    acc = defaultdict(lambda: [0.0, 0])
    for t in T.values():
        if not t["bad0"]:
            acc[t["fam"]][0] += sum(x for _, x in t["dth"]); acc[t["fam"]][1] += len(t["dth"])
    b_f = {f: s / n for f, (s, n) in acc.items() if n}
sc = []
for t in T.values():
    t["uth"], t["uan"] = [], []
    for p, dl in t["dth"]:
        u = min(0.0, dl) if t["bad0"] else (dl - b_f.get(t["fam"], 0.0) if VAR == "sgo1L" else dl)
        t["uth"].append((p, dl, u, t["g_eff"] * u / Z)); sc.append(u)
    for p, dl in t["dan"]:
        u = min(0.0, dl) if t["bad0"] else (max(0.0, dl) if t["win_clean"] else dl)
        t["uan"].append((p, dl, u, t["g_eff"] * u / Z)); sc.append(u)
rms = float(np.sqrt(np.mean(np.square(sc)))) if sc else None
sig = (1 - SIGMA_BETA) * SIG_PREV + SIGMA_BETA * rms if rms is not None else SIG_PREV
# u-term and length term (row totals; per token = total / L_i resp. / |T_i|)
grp = defaultdict(list)
for k, t in T.items():
    grp[t["uid"]].append(k)
for g_, ks in grp.items():
    u = {k: -U_BAD * sig * T[k]["ufrac"] for k in ks}; mu = np.mean(list(u.values()))
    e = {k: 1.0 if (T[k]["budget_any"] or T[k]["bad0"]) else max(0.0, T[k]["tc"] - Z0) / (LMAX - Z0) for k in ks}; me = np.mean(list(e.values()))
    for k in ks:
        T[k]["u_tot"] = (u[k] - mu) / G
        T[k]["e"] = e[k]
        T[k]["len_tot"] = (LAM * sig * (-(e[k] - me)) / G) if VAR == "sgo1L" else 0.0
Z_tgt = float(sum(rows[t["i"]]["L"] for t in T.values())) or 1.0
zf = defaultdict(float)
for i in anc:
    zf[fam_of(rows[i]["d"].get("family_id"))] += rows[i]["L"]
out = {"run": RUN, "step": STEP, "variant": VAR, "G": G, "Z": Z, "Z_tgt": Z_tgt, "Z_anchor": dict(zf), "sigma": sig, "rms_used": rms,
       "lambda": LAM, "b_f": b_f, "teacher_rows": sum(1 for t in T.values() if t["dth"]),
       "kl_weight_per_token": {"target": BETA_KL / Z_tgt, **{f"anchor|{f}": BETA_ANC / v for f, v in zf.items()}},
       "stop_kl_weight_per_position_target": BETA_KL / G}
# item 1
B1 = [(1, 50), (51, 200), (201, 500), (501, 10 ** 9)]
it1 = defaultdict(lambda: {"raw": defaultdict(list), "used": defaultdict(list), "pT_close": [], "pS_close": [], "pT_last200": [], "rows": 0})
for t in T.values():
    if not t["closed"] or not t["uth"]:
        continue
    o = TC[t["key"]]; r = rows[t["i"]]; tc = t["tc"]; x = it1[t["fam"]]; x["rows"] += 1
    for p, dl, u, c in t["uth"]:
        dist = tc - p
        for lo, hi in B1:
            if lo <= dist <= hi:
                x["raw"][f"{lo}-{hi if hi < 10**9 else 'rest'}"].append(dl); x["used"][f"{lo}-{hi if hi < 10**9 else 'rest'}"].append(u)
    if tc < len(o["pstop"]):
        x["pT_close"].append(float(o["pstop"][tc]))
    x["pS_close"].append(math.exp(r["lpS"][tc]))
    x["pT_last200"].append(float(np.mean(o["pstop"][max(0, tc - 200):tc])))
out["item1"] = {f: {"rows": x["rows"], "raw": {b: [len(v), float(np.mean(v))] for b, v in x["raw"].items()},
                    "used": {b: float(np.mean(v)) for b, v in x["used"].items()},
                    "pT_at_close_mean": float(np.mean(x["pT_close"])) if x["pT_close"] else None,
                    "pT_at_close_median": float(np.median(x["pT_close"])) if x["pT_close"] else None,
                    "pS_at_close_mean": float(np.mean(x["pS_close"])) if x["pS_close"] else None,
                    "pS_at_close_median": float(np.median(x["pS_close"])) if x["pS_close"] else None,
                    "pT_last200_mean": float(np.mean(x["pT_last200"])) if x["pT_last200"] else None} for f, x in it1.items()}
# item 2
def table(sel):
    acc = defaultdict(lambda: [0.0, 0, 0.0, 0.0])
    for t in T.values():
        ids = rows[t["i"]]["ids"]
        for p, dl, u, c in t["uth"]:
            if sel(ids, p):
                a = acc[piece(ids[p])]; a[0] += c; a[1] += 1; a[2] += u; a[3] += p
    items = [(s, n, du / n, pp / n, tk) for tk, (s, n, du, pp) in acc.items()]
    pos = sorted(items, key=lambda x: -x[0])[:40]; neg = sorted(items, key=lambda x: x[0])[:40]
    fmt = lambda L: [{"tok": tk, "sum_c": s, "n": n, "mean_delta_used": du, "mean_pos": pp} for s, n, du, pp, tk in L]
    return {"pos": fmt(pos), "neg": fmt(neg), "types": len(items)}
def after_para(ids, p):
    return p > 0 and "\n\n" in piece(ids[p - 1]) or (p > 1 and piece(ids[p - 1]).endswith("\n") and piece(ids[p - 2]).endswith("\n"))
out["item2_all"] = table(lambda ids, p: True)
out["item2_para"] = table(after_para)
# item 3
per = []
for t in T.values():
    c_th = sum(c for _, _, _, c in t["uth"]); c_an = sum(c for _, _, _, c in t["uan"])
    per.append({"fam": t["fam"], "z0": t["tc"], "closed": t["closed"], "budget_any": t["budget_any"], "g_eff": t["g_eff"],
                "opd_think": c_th, "opd_answer": c_an, "u": t["u_tot"], "len": t["len_tot"], "e": t["e"],
                "L": rows[t["i"]]["L"], "kl_weight": BETA_KL * rows[t["i"]]["L"] / Z_tgt,
                "stop_kl_weight": BETA_KL * (t["tc"] + 1) / G, "scored": bool(t["uth"])})
out["item3_rows"] = per
def summ(L):
    if not L:
        return None
    return {k: float(np.mean([x[k] for x in L])) for k in ("z0", "opd_think", "opd_answer", "u", "len", "kl_weight", "stop_kl_weight", "g_eff")} | {"n": len(L)}
for fam in ("T4", "T1pub", "all"):
    P = [x for x in per if fam == "all" or x["fam"] == fam]
    P.sort(key=lambda x: x["z0"])
    q = max(1, len(P) // 4)
    out.setdefault("item3_quarters", {})[fam] = {"shortest": summ(P[:q]), "longest": summ(P[-q:]),
        "closed_corr_len_opd_think": float(np.corrcoef([x["z0"] for x in P if x["closed"] and x["scored"]], [x["opd_think"] for x in P if x["closed"] and x["scored"]])[0, 1]) if sum(1 for x in P if x["closed"] and x["scored"]) > 2 else None,
        "closed_scored_n": sum(1 for x in P if x["closed"] and x["scored"]), "budget_n": sum(1 for x in P if x["budget_any"])}
# think-length bins of the opd think sum (closed / budget)
bins = [(0, 2000), (2000, 4000), (4000, 6000), (6000, 8001)]
out["item3_bins"] = {}
for nm, flt in (("closed", lambda x: x["closed"] and x["scored"]), ("budget_row", lambda x: x["budget_any"])):
    out["item3_bins"][nm] = {f"{a}-{b}": [sum(1 for x in per if flt(x) and a <= x["z0"] < b),
                                          float(np.mean([x["opd_think"] for x in per if flt(x) and a <= x["z0"] < b])) if any(flt(x) and a <= x["z0"] < b for x in per) else None,
                                          float(np.mean([x["len"] for x in per if flt(x) and a <= x["z0"] < b])) if any(flt(x) and a <= x["z0"] < b for x in per) else None,
                                          float(np.mean([x["u"] for x in per if flt(x) and a <= x["z0"] < b])) if any(flt(x) and a <= x["z0"] < b for x in per) else None]
                                for a, b in bins}
json.dump(out, open(OUT, "w"), indent=1)
print("done", OUT, "G", G, "Z", Z, "teacher rows", out["teacher_rows"], "sigma", sig, "b_f", b_f)

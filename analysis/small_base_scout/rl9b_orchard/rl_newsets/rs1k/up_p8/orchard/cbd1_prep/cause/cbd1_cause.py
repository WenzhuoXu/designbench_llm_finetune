"""CBD1_CAUSE readout (coordinator 12-22 16:35): stage 12 (cbd1g19) from stored files only, CPU, deterministic.
usage: python cbd1_cause.py OUTDIR      (trainer Python envs/verl for the tokenizer; no model run)
Q1  per update (progress.jsonl) and per pair of that update's plan batch (cbd1_s5d/data): span weights w_t of
    trainer._cbd_coefficients (y+ think a+/z+, y+ answer 1, y- think a+/z-, y- answer a+/a-), Z, and the per-token
    gradient coefficient on log pi of the three loss terms of losses.compute_policy_loss_dopt_cbd:
      DPO   +-sigma beta w_t / Z        (sigma: the update's logged mean; per-pair sigma is not stored)
      LUFFY w_t / Z * pi g/(pi+g)^2      on y+ only (g = .1); per-token pi is not stored: evaluated at the logged mean
                                        pi on y+ tokens, with the exact range over pi in [0, 1] stated
      KL    kl_coef / N_anchor * dKL/dlog pi on anchor tokens (low_var_kl; per-token values not stored)
Q2  y+ / y- overlap within each pair (token 4-grams, think and answer spans), token lengths, masked shares; the same
    statistics for y+ against the y- of another pair of the same family and stream (seed 0) as the reference level.
Q3  held-out episodes cbd1g19 vs fcr1g17 (same problems and seeds): per solve relative step size, changed parameters,
    move kind, class move (T3 installed / material / offset vs parent; T4 spreader configuration vs parent), feasible,
    raises the best (feasible and becomes the incumbent), outcome kinds, think / answer tokens, think-budget share, reply
    form markers. Paired over (problem, seed), se over problems.
Q5  T1pub Peng_ACBC: every decision of both arms, three seeds (call, verbs, feasible, violated constraints, think)."""
import glob
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

R9 = "/project/community/wxu2/dopt_b1_9b"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
DATA = R9 + "/cbd1_s5d/data"
BETA, GAMMA, KLC = 0.1, 0.1, 0.05
ARMS = {"cbd1": R9 + "/cbd1e_eval/meas/runs/sft/episodes_{f}/cbd1_qwen35_9b_g19",
        "fcr1": R9 + "/fcr1_eval/meas/runs/sft/episodes_{f}/fcr1_qwen35_9b_g17"}
FAMS = ["T1pub", "T2pub", "T3", "T4"]


def mean_se(v):
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    if not v:
        return {"mean": None, "se": None, "n": 0}
    m = sum(v) / len(v)
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else None
    return {"mean": m, "se": se, "n": len(v)}


def med(v):
    v = sorted(v)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def lg(pi):
    return pi * GAMMA / (pi + GAMMA) ** 2


# ── Q1 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
prog = [json.loads(l) for l in open(R9 + "/cbd1e/progress.jsonl")]
plan = json.load(open(DATA + "/plan.json"))
offs = []
with open(DATA + "/pairs.jsonl", "rb") as f:
    o = 0
    for line in f:
        offs.append(o)
        o += len(line)


def pair(i):
    with open(DATA + "/pairs.jsonl", "rb") as f:
        f.seek(offs[i])
        return json.loads(f.readline())


def spans(p):
    sp, sn = p["pos"], p["neg"]
    zp, zn = int(sp["z_len"]), int(sn["z_len"])
    mp, mn = sp["mask"], sn["mask"]
    pz, pa = sum(mp[:zp]), sum(mp[zp:])
    nz, na = sum(mn[:zn]), sum(mn[zn:])
    return {"pz": pz, "pa": pa, "nz": nz, "na": na, "a_plus": pa,
            "wpz": pa / pz if pz else 0.0, "wpa": 1.0, "wnz": pa / nz if nz else 0.0, "wna": pa / na if na else 0.0,
            "Lpz": zp, "Lpa": len(sp["ids"]) - zp, "Lnz": zn, "Lna": len(sn["ids"]) - zn}


q1 = []
for r in prog:
    st = int(r["step"])
    b = plan["batches"][st - 1]
    S = [spans(pair(i)) for i in b]
    Z = 2.0 * sum(s["a_plus"] for s in S)
    sig = float(r["cbd/sigma_mean"])
    pip, pin = float(r["actor/cbd_pi_pos"]), float(r["actor/cbd_pi_neg"])
    row = {"step": st, "pairs": len(b), "Z": Z, "Z_logged": r["cbd/Z"], "sigma": sig, "margin": r["cbd/margin_mean"],
           "dpo_loss": r["cbd/dpo_loss"], "S_pos": r["cbd/S_pos_mean"], "S_neg": r["cbd/S_neg_mean"],
           "pi_pos": pip, "pi_neg": pin, "kl_loss": r.get("actor/kl_loss"), "pg_loss": r.get("actor/pg_loss"),
           "grad_norm": r.get("actor/grad_norm"), "N": r["cbd/N_tokens"], "N_anchor": r["cbd/N_anchor_tokens"],
           "think_budget": {f: r.get(f"cbd/anchor_think_budget_rate_{f}") for f in FAMS},
           "pairs_fam": {f: r.get(f"cbd/pairs_{f}") for f in FAMS}}
    # token-weighted mean of w over the masked-in tokens of each span, and the span's share of the side's total weight
    for k, (wk, nk) in {"y+ think": ("wpz", "pz"), "y+ answer": ("wpa", "pa"), "y- think": ("wnz", "nz"),
                        "y- answer": ("wna", "na")}.items():
        ntok = sum(s[nk] for s in S)
        tot = sum(s[wk] * s[nk] for s in S)
        row[k] = {"tokens": ntok, "w_mean": tot / ntok if ntok else None, "weight_share_of_side": tot / (Z / 2.0),
                  "w_median_pair": med([s[wk] for s in S]),
                  # per-token gradient coefficient (on log pi), in units of 1/Z, at the mean w
                  "dpo_per_token_x1e6": 1e6 * sig * BETA * (tot / ntok) / Z if ntok else None,
                  "luffy_per_token_x1e6_at_mean_pi": (1e6 * lg(pip) * (tot / ntok) / Z) if (ntok and k.startswith("y+")) else 0.0}
    # side totals (sum over the side's tokens of the coefficient): DPO sigma*beta on each side; LUFFY lg(pi) on y+
    row["total_dpo_each_side"] = sig * BETA
    row["total_luffy_y+_at_mean_pi"] = lg(pip)
    row["luffy_loss_value_per_token_at_mean_pi"] = pip / (pip + GAMMA)
    kl = float(r.get("actor/kl_loss") or 0.0)
    row["total_kl_approx"] = KLC * math.sqrt(2.0 * kl) if kl > 0 else 0.0     # |dKL/dlog pi| ~ sqrt(2 KL) near ref
    row["kl_per_anchor_token_x1e6_approx"] = 1e6 * row["total_kl_approx"] / float(r["cbd/N_anchor_tokens"])
    q1.append(row)
json.dump({"updates": q1, "luffy_grad_range": {"max": 0.25, "at_pi=gamma": 0.1, "pi=1": lg(1.0), "pi=.5": lg(0.5),
                                               "pi=.9": lg(0.9), "pi=.3": lg(0.3), "pi=.05": lg(0.05), "pi=.01": lg(0.01)}},
          open(OUT + "/Q1.json", "w"), indent=1)

# ── Q2 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(R9 + "/merged_fcr1g17")
P = [json.loads(l) for l in open(DATA + "/pairs.jsonl")]


def ngr(ids, n=4):
    return [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]


def overlap(a, b, n=4):
    """share of b's token positions covered by an n-gram that also occurs in a; Jaccard of the n-gram sets."""
    A, B = ngr(a, n), ngr(b, n)
    sa, sb = set(A), set(B)
    cov = [0] * len(b)
    for i, g in enumerate(B):
        if g in sa:
            for j in range(i, i + n):
                cov[j] = 1
    return {"cov_b": sum(cov) / len(b) if b else None,
            "jacc": len(sa & sb) / len(sa | sb) if (sa | sb) else None}


def act_split(ids):
    t = tok.decode(ids)
    k = t.find("ACTION:")
    return t[:k] if k >= 0 else t


grp = defaultdict(list)
for i, p in enumerate(P):
    grp[(p["family"], p["stream"])].append(i)
rng = random.Random(0)
q2rows = []
for i, p in enumerate(P):
    sp, sn = p["pos"], p["neg"]
    zp, zn = int(sp["z_len"]), int(sn["z_len"])
    tp, tn = sp["ids"][:zp], sn["ids"][:zn]
    ap, an = sp["ids"][zp:], sn["ids"][zn:]
    rp, rn = tok.encode(act_split(ap), add_special_tokens=False), tok.encode(act_split(an), add_special_tokens=False)
    o_t = overlap(tp, tn)
    o_t2 = overlap(tn, tp)
    o_r = overlap(rp, rn)
    others = [j for j in grp[(p["family"], p["stream"])] if j != i]
    j = rng.choice(others) if others else None
    ref = {}
    if j is not None:
        q = P[j]
        tq = q["neg"]["ids"][:int(q["neg"]["z_len"])]
        ref = {"think_cov_neg": overlap(tp, tq)["cov_b"], "think_jacc": overlap(tp, tq)["jacc"]}
    sa = spans(p)
    q2rows.append({"i": i, "family": p["family"], "stream": p["stream"], "kind": (p.get("source") or {}).get("pos_kind"),
                   "think_pos": zp, "think_neg": zn, "ans_pos": len(ap), "ans_neg": len(an),
                   "masked_think_pos": 1 - sa["pz"] / zp if zp else None, "masked_think_neg": 1 - sa["nz"] / zn if zn else None,
                   "think_cov_neg": o_t["cov_b"], "think_cov_pos": o_t2["cov_b"], "think_jacc": o_t["jacc"],
                   "rat_cov_neg": o_r["cov_b"], "rat_jacc": o_r["jacc"], "ref": ref})
with open(OUT + "/Q2_rows.jsonl", "w") as f:
    for r in q2rows:
        f.write(json.dumps(r) + "\n")
q2 = {}
for key in sorted(set((r["family"], r["stream"]) for r in q2rows)) + [("all", "all")]:
    R = [r for r in q2rows if key == ("all", "all") or (r["family"], r["stream"]) == key]
    q2["|".join(key)] = {"n": len(R), **{k: mean_se([r[k] for r in R])["mean"] for k in
                                         ("think_pos", "think_neg", "ans_pos", "ans_neg", "masked_think_pos", "masked_think_neg",
                                          "think_cov_neg", "think_cov_pos", "think_jacc", "rat_cov_neg", "rat_jacc")},
                         "ref_think_cov_neg": mean_se([r["ref"].get("think_cov_neg") for r in R])["mean"],
                         "ref_think_jacc": mean_se([r["ref"].get("think_jacc") for r in R])["mean"],
                         "think_neg_longer_share": mean_se([float(r["think_neg"] > r["think_pos"]) for r in R])["mean"]}
json.dump(q2, open(OUT + "/Q2.json", "w"), indent=1)

# ── Q3 / Q5 ────────────────────────────────────────────────────────────────────────────────────────────────────────
VERB = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\s*\(")


def verbs(oc, node):
    a = (oc or {}).get("action") or (node or {}).get("action")
    if isinstance(a, dict) and "bundle" in a:
        return [str(x[0]) for x in a["bundle"] if x]
    t = (oc or {}).get("action_text") or (node or {}).get("action_text") or ""
    return [v for v in VERB.findall(t) if v != "BUNDLE"]


def kind(v):
    v = v.upper()
    if v.startswith(("ADD", "REMOVE", "DELETE", "SPLIT", "MERGE", "CONNECT", "DISCONNECT", "TOPO")):
        return "topology"
    if "MATERIAL" in v:
        return "material"
    if v.startswith(("MOVE", "SHIFT", "PLACE", "ROTATE", "TRANSLATE", "SET_JOINT", "SET_NODE")):
        return "geometry"
    return "sizing/param"


def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{pre}/{k}"))
    elif isinstance(d, (list, tuple)):
        for k, v in enumerate(d):
            out.update(flat(v, f"{pre}/{k}"))
    else:
        out[pre] = d
    return out


def t3_sig(d, d0):
    a = [int(v) for v in (d or {}).get("installed") or []]
    b = [int(v) for v in (d0 or {}).get("installed") or []]
    ma, mb = list((d or {}).get("mat") or []), list((d0 or {}).get("mat") or [])
    mat = any(x and y and i < len(ma) and i < len(mb) and ma[i] != mb[i] for i, (x, y) in enumerate(zip(a, b)))
    return "".join(c if f else "-" for c, f in zip("IMO", (a != b, mat, (d or {}).get("offset") != (d0 or {}).get("offset"))))


def t4_cfg(d):
    sp = (d or {}).get("spreader") or {}
    return tuple(sorted((k, (v[0] if isinstance(v, (list, tuple)) else (v.get("mat") if isinstance(v, dict) else v)))
                        for k, v in sp.items() if v))


def feas(n):
    res = (n or {}).get("result") or {}
    return bool(res.get("feasible"))


FORM = {"commit": re.compile(r"\bI commit to\b"), "design_open": re.compile(r"^\s*(Design|The current design|I am looking at|I'm looking at) "),
        "let_me": re.compile(r"\bLet me\b"), "we_need": re.compile(r"\bWe need\b"), "wait": re.compile(r"\b(Wait|Hmm|Actually)\b"),
        "bullets": re.compile(r"^\s*([-*]|\d+\.)\s", re.M)}


def episode(path):
    L = [json.loads(l) for l in open(path) if l.strip()]
    nodes = {}
    sup = next((x for x in L if x.get("type") == "supplied"), None)
    if sup and isinstance(sup.get("node"), dict):
        nodes[sup["node"]["id"]] = sup["node"]
    foot = next((x for x in L if x.get("type") == "footer"), {})
    dec = [x for x in L if x.get("type") == "decision"]
    inc = None
    feas_seen = feas(sup["node"]) if sup else False
    out = {"dec": [], "S_B": (foot.get("score") or {}).get("S_B"), "kinds": Counter()}
    for x in dec:
        oc = x.get("outcome") or {}
        rp = x.get("reply") or {}
        n = x.get("node") if isinstance(x.get("node"), dict) else None
        out["kinds"][oc.get("kind")] += 1
        rec = {"t": x.get("t"), "kind": oc.get("kind"), "call": oc.get("call"), "think": rp.get("think_tokens"),
               "budget": rp.get("think_end") == "budget", "ans": rp.get("answer_tokens"), "post": feas_seen,
               "reason": str(oc.get("reason") or "")[:120]}
        txt = rp.get("reasoning") or ""
        for k, pat in FORM.items():
            rec["f_" + k] = len(pat.findall(txt)) if k == "bullets" else int(bool(pat.search(txt)))
        rec["ans_rationale_word"] = int(str(rp.get("answer") or "").lstrip().lower().startswith("rationale"))
        if n is not None and oc.get("kind") == "solve":
            nodes[n["id"]] = n
            par = nodes.get(n.get("parent"))
            vs = verbs(oc, n)
            rec["verbs"] = vs
            rec["kinds_v"] = sorted(set(kind(v) for v in vs))
            rec["n_edits"] = len(vs)
            rec["feas"] = feas(n)
            rel, ch, cat = [], 0, 0
            if par is not None:
                fa, fb = flat(par.get("design")), flat(n.get("design"))
                for k in set(fa) | set(fb):
                    a, b = fa.get(k), fb.get(k)
                    if a == b:
                        continue
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
                        ch += 1
                        if a != 0:
                            rel.append(abs(b - a) / abs(a))
                    else:
                        cat += 1
                d0, d1 = par.get("design"), n.get("design")
                if "installed" in (d1 or {}):
                    rec["cls"] = t3_sig(d1, d0) != "---"
                    rec["cls_sig"] = t3_sig(d1, d0)
                elif "spreader" in (d1 or {}):
                    rec["cls"] = t4_cfg(d1) != t4_cfg(d0)
            rec["rel_med"] = med(rel)
            rec["rel_max"] = max(rel) if rel else None
            rec["n_num_changed"] = ch
            rec["n_cat_changed"] = cat
            res = n.get("result") or {}
            rec["viol"] = [(c.get("name"), round(float(c.get("margin")), 4)) for c in (res.get("constraints") or [])
                           if c.get("margin") is not None and float(c.get("margin")) < 0]
            rec["obj"] = res.get("objective")
            new_inc = x.get("incumbent")
            rec["raise"] = bool(rec["feas"] and new_inc == n["id"] and inc != n["id"])
            feas_seen = feas_seen or rec["feas"]
        inc = x.get("incumbent", inc)
        out["dec"].append(rec)
    return out


def ep_metrics(e):
    D = e["dec"]
    S = [d for d in D if d["kind"] == "solve" and "feas" in d]
    m = {"S_B": e["S_B"], "decisions": len(D)}
    for k in ("solve", "divergence", "refused", "malformed", "revisit"):
        m["kind_" + k] = sum(1 for d in D if d["kind"] == k) / len(D) if D else None
    m["think"] = mean_se([d["think"] for d in D])["mean"]
    m["think_budget"] = mean_se([float(d["budget"]) for d in D])["mean"]
    m["ans"] = mean_se([d["ans"] for d in D])["mean"]
    for k in FORM:
        m["f_" + k] = mean_se([d["f_" + k] for d in D])["mean"]
    m["ans_rationale_word"] = mean_se([d["ans_rationale_word"] for d in D])["mean"]
    for ph, SS in (("all", S), ("post", [d for d in S if d["post"]]), ("pre", [d for d in S if not d["post"]])):
        if not SS:
            continue
        m[f"{ph}_n_solves"] = len(SS)
        m[f"{ph}_feas"] = mean_se([float(d["feas"]) for d in SS])["mean"]
        m[f"{ph}_raise"] = mean_se([float(d["raise"]) for d in SS])["mean"]
        m[f"{ph}_rel_med"] = mean_se([d["rel_med"] for d in SS])["mean"]
        m[f"{ph}_n_num_changed"] = mean_se([d["n_num_changed"] for d in SS])["mean"]
        m[f"{ph}_n_edits"] = mean_se([d["n_edits"] for d in SS])["mean"]
        for kk in ("topology", "material", "geometry", "sizing/param"):
            m[f"{ph}_has_{kk}"] = mean_se([float(kk in d["kinds_v"]) for d in SS])["mean"]
        C = [d for d in SS if "cls" in d]
        if C:
            m[f"{ph}_cls"] = mean_se([float(d["cls"]) for d in C])["mean"]
            cc = [d for d in C if d["cls"]]
            m[f"{ph}_cls_n"] = len(cc)
            m[f"{ph}_cls_feas_n"] = sum(1 for d in cc if d["feas"])
            m[f"{ph}_cls_raise_n"] = sum(1 for d in cc if d["raise"])
            m[f"{ph}_noncls_n"] = len(C) - len(cc)
            m[f"{ph}_noncls_raise_n"] = sum(1 for d in C if not d["cls"] and d["raise"])
    return m


q3 = {}
peng = {}
for fam in FAMS:
    E = {}
    for arm, pat in ARMS.items():
        for p in sorted(glob.glob(pat.format(f=fam) + "/*__s*.jsonl")):
            pid, s = os.path.basename(p)[:-6].rsplit("__s", 1)
            e = episode(p)
            E[(arm, pid, int(s))] = ep_metrics(e)
            if pid == "T1pub_Peng_ACBC":
                peng[f"{arm}|s{s}"] = e["dec"]
    keys = sorted({(pid, s) for (a, pid, s) in E if a == "cbd1"} & {(pid, s) for (a, pid, s) in E if a == "fcr1"})
    mets = sorted({k for v in E.values() for k in v})
    fam_out = {"paired_episodes": len(keys), "problems": len({k[0] for k in keys})}
    for mk in mets:
        if mk.endswith(("_n", "_feas_n", "_raise_n")) or mk.endswith("_noncls_n"):
            fam_out[mk] = {a: sum((E[(a, pid, s)].get(mk) or 0) for pid, s in keys) for a in ARMS}
            continue
        per_prob = defaultdict(lambda: {"cbd1": [], "fcr1": []})
        for pid, s in keys:
            for a in ARMS:
                v = E[(a, pid, s)].get(mk)
                if v is not None:
                    per_prob[pid][a].append(v)
        ca = [sum(v["cbd1"]) / len(v["cbd1"]) for v in per_prob.values() if v["cbd1"]]
        fa = [sum(v["fcr1"]) / len(v["fcr1"]) for v in per_prob.values() if v["fcr1"]]
        dd = [sum(v["cbd1"]) / len(v["cbd1"]) - sum(v["fcr1"]) / len(v["fcr1"]) for v in per_prob.values()
              if v["cbd1"] and v["fcr1"]]
        fam_out[mk] = {"cbd1": mean_se(ca)["mean"], "fcr1": mean_se(fa)["mean"], "d": mean_se(dd)["mean"],
                       "se": mean_se(dd)["se"], "n_prob": len(dd)}
    q3[fam] = fam_out
    with open(OUT + f"/Q3_episodes_{fam}.jsonl", "w") as f:
        for (a, pid, s), v in sorted(E.items()):
            f.write(json.dumps({"arm": a, "pid": pid, "seed": s, **v}) + "\n")
json.dump(q3, open(OUT + "/Q3.json", "w"), indent=1)
with open(OUT + "/Q5_peng.txt", "w") as f:
    for k in sorted(peng):
        f.write(f"==== {k}\n")
        for d in peng[k]:
            if d["kind"] != "solve" or "feas" not in d:
                f.write(f"  t{d['t']} {d['kind']} {d['reason'][:100]} think {d['think']}\n")
                continue
            if d.get("call") and int(d["call"]) > 40:
                break
            f.write(f"  c{d['call']:>2} feas {int(d['feas'])} raise {int(d['raise'])} think {d['think']} edits {d['n_edits']} "
                    f"num {d['n_num_changed']} rel {None if d['rel_med'] is None else round(d['rel_med'], 3)} "
                    f"verbs {','.join(sorted(Counter(d['verbs'])))} viol {d['viol'][:6]}\n")
print("done", OUT)

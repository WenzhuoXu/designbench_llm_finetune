"""Fit V_F v4: one instance per family and phase (roundtable 20261209-162936-8b24, adopted P7, (3) "model.py",
"fit.py", "alpha per head"). verl python.

  python -m dopt_vm.fit4 --data <ext_v4> --out <dir> --family T1 --phase improve
  python -m dopt_vm.fit4 --out <dir> --report        (fit_report.md from the eight <F>_<phase>_report.json)

Rows of the instance's phase only. S_fit = 95th percentile of the positive realized remaining gains G over the complete
rows of that phase. Level scale k = max(1, |U(incumbent)|) for improve states of T1-T3 (k = 1 for T4 and repair).
Folds: 5 by start, whole groups out of the fit: stored = (source, problem); RL sibling groups and hzn sibling groups
inherit the fold of the stored trajectory they were restored from (fold key = start and its source episode).
Stage 1: every row of the phase; each batch draws the TD (n-step, bootstrapped) rows with share
p_td = min(.5, n_td / (n_mc + n_td)), the Monte Carlo rows otherwise. Stage 2: the rl rows of cap2 / cap3 of the phase
where present, otherwise those of run2 / run2k; each batch half those rows, half complete stored rows.
alpha from left-out sibling groups (fold models' out-of-fold predictions), b = cov(dg, dy) / var(dg) within groups,
se(b) clustered by start (CR1):
  R  complete RL sibling groups (cap1-3, run2, run2k): the post-call-1 state of each sibling; g = V(s), source rl;
     y = realized remaining gain / S_fit.
  H  hzn groups: per sibling i, y_i = mean over its continuations of G_n / S_fit; g_i = rho_F(c_1, c_n) V(s_1,i),
     source cs3. rho_F(c_1, c_n) = [mean realized weighted gain over calls c_1+1..c_n] / [mean over c_1+1..B] over the
     complete cs3 rows of the phase at calls used = c_1 (first row at that call count of each cs3 episode); rho = 1
     when the continuation's window reached its end (complete: c_n = B, the episode ended, or repair reached a
     feasible design).
  Deployed alpha (choose_alpha; coordinator 12-09 amendments): an estimate (R or H) is eligible only with a standard
  error and at least MIN_STARTS = 30 start states (clusters) behind it, otherwise it is treated as absent. Both
  eligible with slopes of opposite sign -> alpha 0 ("R/H sign"); both eligible with the same sign -> clip(b - se(b),
  0, 1) of the one with the smaller se; one eligible -> its clip(b - se(b), 0, 1); none -> 0.
  python -m dopt_vm.fit4 --out <dir> --realpha   re-applies this rule to fitted instances (report JSON + .pt meta).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from dopt_vm.fit import N_FOLDS, _demean, fold_of, s_fit
from dopt_vm.model import HP_V4, Data, Learner, n_params
from dopt_vm.spec import KIND_HZN, SOURCES

RL = SOURCES.index("rl")
CS3 = SOURCES.index("cs3")
PH = {"repair": 0, "improve": 1}


def slope_cl(y, g, keys, clusters) -> dict:
    """Within-group slope of y on g (both demeaned in groups of >= 2 rows), CR1 standard error clustered by start,
    explained share 1 - sum (dy - dg)^2 / sum dy^2 (g as is)."""
    if len(y) == 0:
        return {"rows": 0, "groups": 0}
    dy, keep = _demean(np.asarray(y, np.float64), keys)
    dg, _ = _demean(np.asarray(g, np.float64), keys)
    dy, dg = dy[keep], dg[keep]
    cl = np.asarray(clusters)[keep]
    ng = len({k for k, kp in zip(keys, keep) if kp})
    out = {"rows": int(len(dy)), "groups": int(ng), "clusters": int(len(set(cl)))}
    sgg = float(np.sum(dg * dg))
    if len(dy) == 0 or sgg <= 0:
        return out
    syy = float(np.sum(dy * dy))
    if syy <= 1e-12 * len(dy):
        out["note"] = "realized gains equal within every group"
        return out
    b = float(np.sum(dg * dy) / sgg)
    e = dy - b * dg
    sc = defaultdict(float)
    for c, v in zip(cl, dg * e):
        sc[c] += v
    G = len(sc)
    out.update({"ev": float(1.0 - np.sum((dy - dg) ** 2) / syy), "slope": b,
                "corr": float(np.sum(dg * dy) / np.sqrt(sgg * syy))})
    if G >= 2:
        out["se"] = float(np.sqrt(G / (G - 1) * sum(v * v for v in sc.values())) / sgg)
        out["alpha"] = float(np.clip(b - out["se"], 0.0, 1.0))
    return out


MIN_STARTS = 30      # coordinator 12-09 amendment 1: an estimate needs >= 30 start states behind it, else absent


def choose_alpha(st: dict, min_starts: int = MIN_STARTS):
    """(alpha, source) from {"R": slope_cl(...), "H": slope_cl(...)} (coordinator 12-09 amendments 1-2)."""
    el = {nm: v for nm, v in st.items() if "se" in v and v.get("clusters", 0) >= min_starts}
    if len(el) == 2 and np.sign(el["R"]["slope"]) != np.sign(el["H"]["slope"]):
        return 0.0, "R/H sign"
    if el:
        _se, nm = min((v["se"], nm) for nm, v in el.items())
        return float(el[nm]["alpha"]), nm
    return 0.0, "none"


def first_rows(z, sel):
    """Per trajectory: {calls: (row, G, phase, complete)} of the first row at each call count (rows in t order)."""
    out = defaultdict(dict)
    idx = np.nonzero(sel)[0]
    order = idx[np.lexsort((z["r_j"][idx], z["r_traj"][idx]))]
    for i in order:
        d = out[int(z["r_traj"][i])]
        c = int(z["r_calls"][i])
        if c not in d:
            d[c] = (i, float(z["r_G"][i]), int(z["r_phase"][i]), bool(z["r_complete"][i]))
    return out


class Rho:
    """rho_F(c_1, c_n) of one phase from the complete cs3 pool episodes."""

    def __init__(self, z, phase: int):
        sel = (z["r_stage"] == "cs3") & (z["r_kind"] != KIND_HZN)
        self.tr = first_rows(z, sel)
        self.phase = phase
        self.cache = {}
        self.fallback = 0

    def __call__(self, c1: int, cn: int):
        key = (c1, cn)
        if key not in self.cache:
            num = den = 0.0
            n = 0
            for d in self.tr.values():
                x = d.get(c1)
                if x is None or not x[3] or x[2] != self.phase:
                    continue
                later = [d[c] for c in d if c >= cn]
                rest = 0.0
                if later:
                    y = min(later, key=lambda q: q[0])          # first row at calls >= c_n
                    rest = y[1] if y[2] == self.phase else 0.0
                num += x[1] - rest
                den += x[1]
                n += 1
            self.cache[key] = (num / den) if (n and den > 0) else None
        r = self.cache[key]
        if r is None:
            self.fallback += 1
            return 1.0
        return float(np.clip(r, 0.0, 1.0))


def _seed(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


def _atomic(path: str, write) -> None:
    """write(f) into a temporary file object, closed, then renamed over path."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def run(a):
    # restart-safe (preempt partition): an instance whose report exists is skipped; folds finished before a preemption
    # are read back from the fold file; each fold and the deployed fit seed their own generators (fold k: k + 1,
    # deployed: 0), so a resumed instance trains exactly as an uninterrupted one
    final = os.path.join(a.out, f"{a.family}_{a.phase}_report.json")
    if os.path.exists(final):
        print(f"[vm4 {a.family}|{a.phase}] report exists: skipped", flush=True)
        return
    dev = torch.device(os.environ.get("VM_DEVICE", "cuda"))      # VM_DEVICE=cpu: CPU fit (OMP_NUM_THREADS threads)
    if dev.type == "cpu" and os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    os.makedirs(a.out, exist_ok=True)
    p = PH[a.phase]
    z = dict(np.load(os.path.join(a.data, f"{a.family}.npz"), allow_pickle=False))
    S = {0: s_fit(z, 0), 1: s_fit(z, 1)}
    hp = dict(HP_V4, phase=p, rel_scale=True)
    n_prob = int(max(51, z["s_pidx"].max() + 1))
    data = Data(z, S, dev, family=a.family, rel_scale=True)
    names = z["traj_names"]
    src, stage, kind = z["r_src"], z["r_stage"], z["r_kind"]
    rl = src == RL
    stored = ~rl & (kind != KIND_HZN)
    # folds: stored by (source, problem); RL and hzn rows inherit the fold of the stored trajectory they started from
    row_fold = np.array([fold_of(g) for g in z["r_fkey"]])
    tfold = np.full(len(names), -1)
    tfold[z["r_traj"][stored]] = row_fold[stored]
    ft = z["r_from_traj"]
    inherit = (~stored) & (ft >= 0) & (tfold[np.maximum(ft, 0)] >= 0)
    row_fold = np.where(inherit, tfold[np.maximum(ft, 0)], row_fold)
    from_fold = np.where(ft >= 0, tfold[np.maximum(ft, 0)], -1)
    ph = z["r_phase"] == p
    comp = z["r_complete"]
    s2 = ph & rl & np.isin(stage, ["cap2", "cap3"])
    s2_from = "cap2/cap3"
    if not s2.any():
        s2 = ph & rl & np.isin(stage, ["run2", "run2k"])
        s2_from = "run2/run2k" if s2.any() else "none"
    rep = ph & ~rl & comp
    T = lambda m: torch.as_tensor(np.nonzero(m)[0], device=dev)

    def fit_one(mask, tag):
        r1 = mask & ph
        n_mc, n_td = int((r1 & comp).sum()), int((r1 & ~comp).sum())
        p_td = min(0.5, n_td / max(1, n_mc + n_td))
        st1 = int(np.clip(a.ep1 * r1.sum() / hp["batch"], a.min1, a.max1))
        ln = Learner(n_prob, hp, dev)
        if n_mc == 0:
            h1 = ln.train(data, T(r1 & ~comp), st1, hp["lr"], hp["lr"] / 10, tag=f"{tag} s1")
        elif n_td == 0:
            h1 = ln.train(data, T(r1 & comp), st1, hp["lr"], hp["lr"] / 10, tag=f"{tag} s1")
        else:
            h1 = ln.train(data, T(r1 & comp), st1, hp["lr"], hp["lr"] / 10, tag=f"{tag} s1",
                          rows2=T(r1 & ~comp), share2=p_td)
        m2, mr = mask & s2, mask & rep
        st2, h2 = 0, []
        if m2.any():
            st2 = int(np.clip(a.ep2 * m2.sum() / hp["batch"], a.min2, a.max2))
            h2 = ln.train(data, T(m2), st2, hp["lr2"], hp["lr2"] / 10, tag=f"{tag} s2",
                          rows2=T(mr) if mr.any() else None)
        return ln, {"n_mc": n_mc, "n_td": n_td, "p_td": p_td, "stage1": st1, "stage2": st2, "stage2_rows": int(m2.sum()),
                    "loss1": float(np.mean(h1[-200:])) if h1 else None, "loss2": float(np.mean(h2[-200:])) if h2 else None}

    t0 = time.time()
    tag = f"{a.family}|{a.phase}"
    oof = np.full(len(z["r_G"]), np.nan, np.float32)
    fold_info = []
    ffile = os.path.join(a.out, f".{a.family}_{a.phase}_folds.npz")
    if os.path.exists(ffile):
        fz = np.load(ffile, allow_pickle=False)
        oof = fz["oof"].copy()
        fold_info = json.loads(str(fz["info"]))
        print(f"[vm4 {tag}] resumed after fold {len(fold_info) - 1}", flush=True)
    for k in range(len(fold_info), N_FOLDS):
        _seed(k + 1)
        fit = (row_fold != k) & (from_fold != k)
        ln, info = fit_one(fit, f"{tag} f{k}")
        ev_rows = ph & (row_fold == k)
        oof[ev_rows] = ln.predict(data, T(ev_rows))
        fold_info.append(info)
        _atomic(ffile, lambda f: np.savez(f, oof=oof, info=np.asarray(json.dumps(fold_info))))
        print(f"[vm4 {tag}] fold {k} {info} {time.time() - t0:.0f}s", flush=True)
        del ln
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    _seed(0)
    ln, info = fit_one(np.ones(len(z["r_G"]), bool), f"{tag} all")
    yn = z["r_G"] / S[p]
    rep_ = {"family": a.family, "phase": a.phase, "hp": hp, "params": n_params(ln.model), "S_fit": S[p],
            "stage2_from": s2_from, "deployed": info, "folds": fold_info, "seconds": None}
    by = Counter()
    for s_, c_, k_ in zip(src[ph], comp[ph], kind[ph]):
        by[f"{'hzn' if k_ == KIND_HZN else SOURCES[s_]}_{'mc' if c_ else 'td'}"] += 1
    rep_["rows"] = dict(sorted(by.items()))
    # overall OOF figures on complete rows
    e = ph & comp & ~np.isnan(oof)
    if e.sum() >= 3:
        rep_["oof_complete"] = {"rows": int(e.sum()),
                                "ev": float(1 - np.var(yn[e] - oof[e]) / max(np.var(yn[e]), 1e-12))}
    fk = z["r_fkey"]
    # within (problem, source, calls)
    keys = [f"{q}|{'hzn' if k_ == KIND_HZN else SOURCES[s_]}|{c}" for q, s_, k_, c in
            zip(z["r_problem"][e], src[e], kind[e], z["r_calls"][e])]
    rep_["within_problem_source_calls"] = slope_cl(yn[e], oof[e], keys, fk[e])
    # R: post-call-1 state of each RL sibling
    R_rows = []
    first = defaultdict(list)
    for i in np.nonzero(rl)[0]:
        first[z["r_sib"][i]].append(i)
    for sib, ii in first.items():
        ii = sorted(ii, key=lambda q: z["r_j"][q])
        c0 = int(z["r_calls"][ii[0]]) if z["r_j"][ii[0]] == 0 else None
        if c0 is None:
            continue
        post = [q for q in ii if z["r_calls"][q] == c0 + 1]
        if post:
            R_rows.append(post[0])
    R_rows = np.asarray(R_rows, np.int64)
    R_rows = R_rows[(z["r_phase"][R_rows] == p) & ~np.isnan(oof[R_rows])] if len(R_rows) else R_rows
    grp_ok = defaultdict(lambda: True)
    for i in R_rows:
        grp_ok[z["r_group"][i]] &= bool(comp[i])
    R_rows = np.asarray([i for i in R_rows if grp_ok[z["r_group"][i]]], np.int64)
    # H: hzn siblings at s_1 (j = 0 rows: one per continuation)
    rho = Rho(z, p)
    hz = np.nonzero((kind == KIND_HZN) & (z["r_j"] == 0) & ph & ~np.isnan(oof))[0]
    sibs = defaultdict(list)
    for i in hz:
        sibs[z["r_sib"][i]].append(i)
    H = []
    for sib, ii in sibs.items():
        c1 = int(z["r_calls"][ii[0]])
        rr = [1.0 if comp[i] else rho(c1, int(z["r_cend"][i])) for i in ii]
        H.append({"y": float(np.mean(yn[ii])), "v": float(np.mean(oof[ii])), "g": float(np.mean(oof[ii]) * np.mean(rr)),
                  "group": z["r_group"][ii[0]], "start": fk[ii[0]], "r1": float(z["r_r1"][ii[0]]),
                  "n": len(ii), "rho": float(np.mean(rr))})
    res = {}
    for nm, subset in (("all", lambda r1: True), ("equal_level", lambda r1: abs(r1) <= 1e-12)):
        m = np.asarray([subset(z["r_r1"][i]) for i in R_rows], bool) if len(R_rows) else np.zeros(0, bool)
        ri = R_rows[m] if len(R_rows) else R_rows
        Rst = slope_cl(yn[ri], oof[ri], list(z["r_group"][ri]), fk[ri])
        hh = [x for x in H if subset(x["r1"])]
        Hst = slope_cl([x["y"] for x in hh], [x["g"] for x in hh], [x["group"] for x in hh], [x["start"] for x in hh])
        res[nm] = {"R": Rst, "H": Hst}
    alpha, which = choose_alpha(res["all"])
    rep_.update({"alpha": float(alpha), "alpha_from": which, "groups": res,
                 "rho_fallback": rho.fallback, "hzn_siblings": len(H),
                 "rho_mean": float(np.mean([x["rho"] for x in H])) if H else None})
    rep_["seconds"] = round(time.time() - t0, 1)
    pmap = {}
    for pid, pi in zip(z["r_problem"], z["r_pidx"]):
        if int(pi) > 0:
            pmap[str(pid)] = int(pi)
    meta = {"n_prob": n_prob, "S_fit": {a.phase: S[p]}, "alpha": {a.phase: float(alpha)}, "phase": a.phase,
            "problem_index": pmap, "family": a.family, "sources": SOURCES, "version": "V_F_v4"}
    _atomic(os.path.join(a.out, f"V_{a.family}_{a.phase}.pt"), lambda f: ln.save(f, meta))
    _atomic(os.path.join(a.out, f"{a.family}_{a.phase}_oof.npy"), lambda f: np.save(f, oof))
    _atomic(final, lambda f: f.write(json.dumps(rep_, indent=1).encode()))     # written last: marks the instance done
    if os.path.exists(ffile):
        os.remove(ffile)
    print(f"[vm4 {tag}] done {rep_['seconds']}s S_fit {S[p]:.4g} alpha {alpha:.3f} ({which})", flush=True)


def report(a):
    reps = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "T?_*_report.json")))]
    reps.sort(key=lambda r: (r["family"], 0 if r["phase"] == "repair" else 1))
    f3 = lambda x, k: (f"{x[k]:.3f}" if k in x else "-")
    sl = lambda x: (f"{x['slope']:.2f} ({x['se']:.2f})" if "se" in x else (f"{x['slope']:.2f}" if "slope" in x else "-"))
    L = ["# Value model V_F v4, fit report", "",
         "Roundtable 20261209-162936-8b24, adopted P7, (3). One instance per family and phase (arch mean, d 64, "
         "changed-token pool; improve V = k softplus(a h_scaled + Delta) calls left / B). Units: realized remaining "
         "S_B-weighted level gain / S_fit,{F,phase}. Figures on sibling groups left out of the fit (5 folds by start; "
         "out-of-fold predictions). b = cov(dg, dy) / var(dg) within groups, se clustered by start (CR1), "
         "EV = 1 - sum (dy - dg)^2 / sum dy^2. alpha candidate = clip(b - se, 0, 1); deployed (coordinator 12-09 "
         f"amendments): R or H eligible only with >= {MIN_STARTS} start states; both eligible with opposite slope signs "
         "-> 0 (R/H sign); both eligible, same sign -> the candidate with the smaller se; one eligible -> its candidate; "
         "none -> 0.", "",
         "R = complete RL sibling groups (cap1-3, run2, run2k), post-call-1 state of each sibling, g = V(s) at source rl. "
         "H = hzn1/hzn2 sibling groups, y_i = mean over continuations of G_n / S_fit, g_i = rho_F(c_1, c_n) V(s_1,i) at "
         "source cs3. Equal-level subset: siblings whose call-1 reward is 0.", ""]
    for sub, title in (("all", "All siblings"), ("equal_level", "Equal-level subset (call-1 reward 0)")):
        L += [f"## {title}", "",
              "| family | head | R rows (groups, starts) | R EV | R slope (se) | R alpha cand. | H siblings (groups, starts) | H EV | H slope (se) | H alpha cand. |"
              + (" alpha deployed |" if sub == "all" else ""),
              "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if sub == "all" else "")]
        for r in reps:
            R, H = r["groups"][sub]["R"], r["groups"][sub]["H"]
            row = (f"| {r['family']} | {r['phase']} | {R.get('rows', 0):,} ({R.get('groups', 0):,}, {R.get('clusters', 0):,}) | "
                   f"{f3(R, 'ev')} | {sl(R)} | {f3(R, 'alpha')} | {H.get('rows', 0):,} ({H.get('groups', 0):,}, "
                   f"{H.get('clusters', 0):,}) | {f3(H, 'ev')} | {sl(H)} | {f3(H, 'alpha')} |")
            if sub == "all":
                row += f" {r['alpha']:.3f} ({r['alpha_from']}) |"
            L.append(row)
        L.append("")
        if sub == "all" and any("alpha_prev" in r for r in reps):
            ch = [f"{r['family']} {r['phase']} {r['alpha_prev']:.3f} ({r['alpha_from_prev']}) -> {r['alpha']:.3f} "
                  f"({r['alpha_from']})" for r in reps if "alpha_prev" in r
                  and abs(r["alpha_prev"] - r["alpha"]) > 1e-12]
            L += ["Heads whose deployed alpha changes under the 12-09 amendments (fit --realpha; weights and S_fit "
                  "unchanged): " + ("; ".join(ch) if ch else "none") + ".", ""]
    L += ["## Within (problem, source, calls used), out-of-fold complete rows", "",
          "| family | head | rows (groups, starts) | EV | slope (se) | OOF complete rows EV (rows) |", "|---|---|---|---|---|---|"]
    for r in reps:
        w = r["within_problem_source_calls"]
        o = r.get("oof_complete", {})
        L.append(f"| {r['family']} | {r['phase']} | {w.get('rows', 0):,} ({w.get('groups', 0):,}, {w.get('clusters', 0):,}) | "
                 f"{f3(w, 'ev')} | {sl(w)} | {f3(o, 'ev')} ({o.get('rows', 0):,}) |")
    L += ["", "## Rows and fit", "",
          "| family | head | rows by source | S_fit | p_td | steps s1 / s2 (stage-2 rows from) | loss s1 / s2 | rho mean (fallbacks) | params | seconds |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in reps:
        d = r["deployed"]
        rows = ", ".join(f"{k} {v:,}" for k, v in r["rows"].items())
        rm = "-" if r["rho_mean"] is None else f"{r['rho_mean']:.3f}"
        l2 = "-" if d["loss2"] is None else f"{d['loss2']:.4f}"
        L.append(f"| {r['family']} | {r['phase']} | {rows} | {r['S_fit']:.4g} | {d['p_td']:.3f} | {d['stage1']} / {d['stage2']} "
                 f"({r['stage2_from']}, {d['stage2_rows']:,}) | {d['loss1']:.4f} / {l2} | {rm} ({r['rho_fallback']}) | "
                 f"{r['params']:,} | {r['seconds']} |")
    open(os.path.join(a.out, "fit_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def realpha(a):
    """Re-apply choose_alpha to the fitted instances in a.out: alpha / alpha_from of each <F>_<phase>_report.json
    (the first values kept as alpha_prev / alpha_from_prev) and alpha in the meta of V_<F>_<phase>.pt (weights,
    optimizer state and every other meta entry as saved). Temporary file + rename for each file."""
    for f in sorted(glob.glob(os.path.join(a.out, "T?_*_report.json"))):
        r = json.load(open(f))
        alpha, which = choose_alpha(r["groups"]["all"])
        if "alpha_prev" not in r:
            r["alpha_prev"], r["alpha_from_prev"] = r["alpha"], r["alpha_from"]
        r["alpha"], r["alpha_from"] = float(alpha), which
        r["alpha_rule"] = f"choose_alpha: >= {MIN_STARTS} start states, R/H sign conflict -> 0 (coordinator 12-09)"
        pt = os.path.join(a.out, f"V_{r['family']}_{r['phase']}.pt")
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        ck["alpha"] = {**ck.get("alpha", {}), r["phase"]: float(alpha)}
        _atomic(pt, lambda q: torch.save(ck, q))
        _atomic(f, lambda q: q.write(json.dumps(r, indent=1).encode()))
        print(f"[realpha] {r['family']} {r['phase']}: {r['alpha_prev']:.3f} ({r['alpha_from_prev']}) -> "
              f"{alpha:.3f} ({which})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--family")
    ap.add_argument("--phase", choices=list(PH))
    ap.add_argument("--ep1", type=float, default=6.0)
    ap.add_argument("--ep2", type=float, default=2.0)
    ap.add_argument("--max1", type=int, default=6000)
    ap.add_argument("--max2", type=int, default=1500)
    ap.add_argument("--min1", type=int, default=1500)
    ap.add_argument("--min2", type=int, default=300)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--realpha", action="store_true", help="re-apply choose_alpha to the fitted instances in --out")
    a = ap.parse_args()
    if a.realpha:
        realpha(a)
    elif a.report:
        report(a)
    else:
        run(a)


if __name__ == "__main__":
    main()

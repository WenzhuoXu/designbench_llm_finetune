"""Fit V_F of one family on the GPU (PLAN_value_model_20261209.md (A) "Fit", decisions 2 and 4). verl python.

  python -m dopt_vm.fit --data <ext dir> --out <dir> --family T1 [--arch set|mean]
  python -m dopt_vm.fit --out <dir> --report          (fit_report.md from the four <F>_report.json)

S_fit,{F,phase} = 95th percentile of the positive realized remaining gains G of the family's complete rows of that
phase (1.0 if none). Stage 1: all rows, all sources (source embedding), MC rows against G / S_fit, TD rows against
G / S_fit + V_target(s_boot). Stage 2: fine-tune on source = rl rows of cap2 and cap3. Plain expectation targets.
Held-out evaluation: 5 folds by trajectory over the stored episodes (teacher, base, cs3); each fold's model is fitted
without that fold's trajectories (and without rl sessions branched directly from them) and predicts the complete rows
of the held-out trajectories. On those out-of-fold rows, per head:
  EV overall           1 - var(y - V) / var(y)
  EV within problem    the same after subtracting each problem's mean of y and of V
  alpha_{F,phase}      clip(cov(dV, dG) / var(dV), 0, 1), dV and dG differences from the mean over rows of the same
                       problem at equal calls used (groups of >= 2 rows), in S_fit units
The deployed model is fitted on all rows the same way (stage 1 + stage 2) and saved with S_fit and alpha.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from dopt_vm.model import HP, Data, Learner, n_params
from dopt_vm.spec import SOURCES

N_FOLDS = 5
RL = SOURCES.index("rl")
PH = {0: "repair", 1: "improve"}


def fold_of(name: str) -> int:
    return int(hashlib.sha1(str(name).encode()).hexdigest()[:8], 16) % N_FOLDS


def s_fit(z, phase: int) -> float:
    m = z["r_complete"] & (z["r_phase"] == phase)
    G = z["r_G"][m]
    G = G[G > 0]
    return float(np.percentile(G, 95)) if len(G) else 1.0


def _demean(x, keys):
    out = np.empty_like(x)
    idx = defaultdict(list)
    for i, k in enumerate(keys):
        idx[k].append(i)
    keep = np.zeros(len(x), bool)
    for k, ii in idx.items():
        ii = np.asarray(ii)
        out[ii] = x[ii] - x[ii].mean()
        keep[ii] = len(ii) >= 2
    return out, keep


def stats(y, v, prob, calls) -> dict:
    if len(y) < 3:
        return {"n": int(len(y))}
    ev = 1.0 - np.var(y - v) / max(np.var(y), 1e-12)
    dy, _ = _demean(y, prob)
    dv, _ = _demean(v, prob)
    ev_wp = 1.0 - np.sum((dy - dv) ** 2) / max(np.sum(dy ** 2), 1e-12)
    keys = [f"{p}|{c}" for p, c in zip(prob, calls)]
    gy, k1 = _demean(y, keys)
    gv, _ = _demean(v, keys)
    gy, gv = gy[k1], gv[k1]
    alpha = float(np.clip(np.sum(gv * gy) / np.sum(gv ** 2), 0.0, 1.0)) if np.sum(gv ** 2) > 0 else 0.0
    ev_wpc = 1.0 - np.sum((gy - gv) ** 2) / max(np.sum(gy ** 2), 1e-12) if len(gy) else float("nan")
    return {"n": int(len(y)), "problems": int(len(set(prob))), "ev": float(ev), "ev_wp": float(ev_wp),
            "ev_wpc": float(ev_wpc), "n_pc": int(len(gy)), "alpha": alpha}


def group_stats(y, v, keys) -> dict:
    """Within-group EV and alpha = clip(cov(dV, dG) / var(dV), 0, 1) over groups of >= 2 rows (d = minus group mean)."""
    if len(y) == 0:
        return {"rows": 0, "groups": 0}
    gy, k1 = _demean(y, keys)
    gv, _ = _demean(v, keys)
    gy, gv = gy[k1], gv[k1]
    ng = len({k for k, keep in zip(keys, k1) if keep})
    if len(gy) == 0 or np.sum(gv ** 2) <= 0:
        return {"rows": int(len(gy)), "groups": int(ng)}
    if np.sum(gy ** 2) <= 1e-8 * len(gy):
        return {"rows": int(len(gy)), "groups": int(ng), "note": "realized G equal within every group"}
    b = float(np.sum(gv * gy) / np.sum(gv ** 2))
    dof = max(len(gy) - ng - 1, 1)                     # rows minus one mean per group minus the slope
    return {"rows": int(len(gy)), "groups": int(ng),
            "ev": float(1.0 - np.sum((gy - gv) ** 2) / max(np.sum(gy ** 2), 1e-12)),
            "alpha": float(np.clip(b, 0.0, 1.0)),
            "slope_raw": b, "slope_se": float(np.sqrt(np.sum((gy - b * gv) ** 2) / dof / np.sum(gv ** 2))),
            "corr": float(np.sum(gv * gy) / np.sqrt(np.sum(gv ** 2) * max(np.sum(gy ** 2), 1e-12)))}


def run_family(a):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    np.random.seed(0)
    z = dict(np.load(os.path.join(a.data, f"{a.family}.npz"), allow_pickle=False))
    S = {0: s_fit(z, 0), 1: s_fit(z, 1)}
    hp = dict(HP, arch=a.arch, rel_scale=bool(a.rel_scale))
    n_prob = int(max(51, z["s_pidx"].max() + 1))
    data = Data(z, S, dev, family=a.family, rel_scale=a.rel_scale)
    names = z["traj_names"]
    src, stage = z["r_src"], z["r_stage"]
    stored = src != RL
    if a.group_folds:
        # v3 (coordinator 12-09): whole groups out of the fit. Stored: every trajectory of one source on one problem
        # (all teacher seeds of a problem together). RL: every session restored from the same start (from_episode,
        # at_decision), so each sibling group is out as a whole, together with the stored trajectory it was restored
        # from when that trajectory is in the data.
        row_fold = np.array([fold_of(g) for g in z["r_fkey"]])
        tfold = np.full(len(names), -1)
        tfold[z["r_traj"][stored]] = row_fold[stored]
        ft = z["r_from_traj"]
        inherit = (~stored) & (ft >= 0) & (tfold[np.maximum(ft, 0)] >= 0)
        row_fold = np.where(inherit, tfold[np.maximum(ft, 0)], row_fold)
    else:
        tfold = np.array([fold_of(n) for n in names])
        row_fold = np.where(stored, tfold[z["r_traj"]], -1)
    from_fold = np.where(z["r_from_traj"] >= 0, tfold[np.maximum(z["r_from_traj"], 0)], -1)
    rl2 = (src == RL) & np.isin(stage, ["cap2", "cap3"])
    T = lambda m: torch.as_tensor(np.nonzero(m)[0], device=dev)

    def steps(n1, n2):
        return int(np.clip(a.ep1 * n1 / hp["batch"], a.min1, a.max1)), int(np.clip(a.ep2 * n2 / hp["batch"], a.min2, a.max2))

    t0 = time.time()
    oof = np.full(len(z["r_G"]), np.nan, np.float32)
    folds = [] if a.no_folds else range(N_FOLDS)
    for k in folds:
        fit = (row_fold != k) & (from_fold != k)
        s1, s2 = steps(fit.sum(), (fit & rl2).sum())
        ln = Learner(n_prob, hp, dev)
        ln.train(data, T(fit), s1, hp["lr"], hp["lr"] / 10, tag=f"{a.family} f{k} s1")
        if (fit & rl2).sum() > 0:
            ln.train(data, T(fit & rl2), s2, hp["lr2"], hp["lr2"] / 10, tag=f"{a.family} f{k} s2",
                     rows2=T(fit & stored & z["r_complete"]) if a.s2_replay else None)
        ev_rows = (row_fold == k) & z["r_complete"]
        oof[ev_rows] = ln.predict(data, T(ev_rows))
        print(f"[vm {a.family}] fold {k} done ({s1}+{s2} steps) {time.time() - t0:.0f}s", flush=True)
        del ln
        torch.cuda.empty_cache()
    # deployed model: all rows
    s1, s2 = steps(len(z["r_G"]), rl2.sum())
    ln = Learner(n_prob, hp, dev)
    h1 = ln.train(data, T(np.ones(len(z["r_G"]), bool)), s1, hp["lr"], hp["lr"] / 10, tag=f"{a.family} all s1")
    h2 = ln.train(data, T(rl2), s2, hp["lr2"], hp["lr2"] / 10, tag=f"{a.family} all s2",
                  rows2=T(stored & z["r_complete"]) if a.s2_replay else None) if rl2.sum() else []
    rep = {"family": a.family, "arch": a.arch, "hp": hp, "s2_replay": bool(a.s2_replay), "min1": a.min1, "params": n_params(ln.model), "S_fit": {PH[p]: S[p] for p in S},
           "steps": {"stage1": s1, "stage2": s2}, "final_loss": {"stage1": float(np.mean(h1[-200:])),
                                                                "stage2": float(np.mean(h2[-200:])) if h2 else None},
           "seconds": round(time.time() - t0, 1), "heads": {}}
    yn = z["r_G"] / np.where(z["r_phase"] == 1, S[1], S[0])
    for p in (0, 1):
        m = z["r_phase"] == p
        by = Counter()
        for s_, c_ in zip(src[m], z["r_complete"][m]):
            by[f"{SOURCES[s_]}_{'mc' if c_ else 'td'}"] += 1
        e = m & ~np.isnan(oof) & stored
        st = stats(yn[e], oof[e], z["r_problem"][e], z["r_calls"][e])
        hd = {"rows": dict(sorted(by.items())), "rows_total": int(m.sum()), "oof": st, "alpha": st.get("alpha", 0.0)}
        if a.group_folds:
            # same problem AND same policy source at equal calls used, rows after the shared start state (j > 0)
            jt = m & ~np.isnan(oof) & (src == SOURCES.index("teacher")) & (z["r_j"] > 0)
            hd["teacher_groups"] = group_stats(yn[jt], oof[jt], [f"{q}|{c}" for q, c in zip(z["r_group"][jt], z["r_calls"][jt])])
            js = m & ~np.isnan(oof) & (src == RL) & (z["r_j"] > 0)
            hd["sibling_groups"] = group_stats(yn[js], oof[js], [f"{g}|{c}" for g, c in zip(z["r_group"][js], z["r_calls"][js])])
            sg = hd["sibling_groups"]
            hd["alpha"] = sg.get("alpha", 0.0)
            hd["alpha_from"] = "sibling groups" if "alpha" in sg else "not measured (no left-out sibling group with >= 2 complete rows at equal calls): 0"
        rep["heads"][PH[p]] = hd
    alpha = {PH[p]: rep["heads"][PH[p]]["alpha"] for p in (0, 1)}
    pmap = {}
    for pid, pi in zip(z["r_problem"], z["r_pidx"]):
        if int(pi) > 0:
            pmap[str(pid)] = int(pi)
    os.makedirs(a.out, exist_ok=True)
    ln.save(os.path.join(a.out, f"V_{a.family}.pt"), {"n_prob": n_prob, "S_fit": rep["S_fit"], "alpha": alpha,
                                                    "problem_index": pmap, "family": a.family, "sources": SOURCES})
    json.dump(rep, open(os.path.join(a.out, f"{a.family}_report.json"), "w"), indent=1)
    np.save(os.path.join(a.out, f"{a.family}_oof.npy"), oof)
    print(f"[vm {a.family}] done {rep['seconds']}s S_fit {rep['S_fit']} alpha {alpha}", flush=True)


def report(a):
    reps = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out, "T?_report.json")))]
    L = ["# Value model V_F, fit report", "",
         "PLAN_value_model_20261209.md part (A) with decisions 1-5. Units: remaining S_B-weighted level gain / "
         "S_fit,{F,phase}. Out-of-fold (OOF) rows: complete rows of stored episodes, predicted by a model fitted "
         "without their trajectory (5 folds by trajectory). EV wp = within problem; EV wpc = within problem at equal "
         "calls used, the groups alpha is computed on.", ""]
    L.append("| family | head | rows (source_mc / _td) | S_fit | alpha | OOF rows (problems) | EV overall | EV within problem | EV wpc (rows) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in reps:
        for h in ("repair", "improve"):
            x = r["heads"][h]
            o = x["oof"]
            rows = ", ".join(f"{k} {v:,}" for k, v in x["rows"].items())
            if o.get("n", 0) >= 3:
                L.append(f"| {r['family']} | {h} | {rows} | {r['S_fit'][h]:.4g} | {x['alpha']:.3f} | {o['n']:,} "
                         f"({o['problems']}) | {o['ev']:.3f} | {o['ev_wp']:.3f} | {o['ev_wpc']:.3f} ({o['n_pc']:,}) |")
            else:
                L.append(f"| {r['family']} | {h} | {rows} | {r['S_fit'][h]:.4g} | {x['alpha']:.3f} | {o.get('n', 0)} | - | - | - |")
    if any("sibling_groups" in r["heads"][h] for r in reps for h in r["heads"]):
        L += ["", "Same problem AND same policy source at equal calls used, on groups left out of the fit as a whole, rows "
              "after the shared start state (j > 0), complete rows (realized remaining gain). Teacher: the teacher's seeds "
              "of one problem. Sibling: one RL sibling group (same update, same restored start). alpha deployed = the "
              "sibling-group figure.", "",
              "| family | head | teacher groups: rows (groups) | EV | slope (se) | sibling groups: rows (groups) | EV | slope (se) | alpha deployed |",
              "|---|---|---|---|---|---|---|---|---|"]
        f = lambda x, k: (f"{x[k]:.3f}" if k in x else "-")
        sl = lambda x: (f"{x['slope_raw']:.2f} ({x['slope_se']:.2f})" if "slope_se" in x else f(x, "slope_raw"))
        for r in reps:
            for h in ("repair", "improve"):
                tg, sg = r["heads"][h].get("teacher_groups", {}), r["heads"][h].get("sibling_groups", {})
                L.append(f"| {r['family']} | {h} | {tg.get('rows', 0):,} ({tg.get('groups', 0):,}) | {f(tg, 'ev')} | "
                         f"{sl(tg)} | {sg.get('rows', 0):,} ({sg.get('groups', 0):,}) | {f(sg, 'ev')} | "
                         f"{sl(sg)} | {r['heads'][h]['alpha']:.3f} |")
    L += ["", "| family | arch | parameters | steps stage 1 / 2 | final loss stage 1 / 2 | seconds |", "|---|---|---|---|---|---|"]
    for r in reps:
        fl = r["final_loss"]
        L.append(f"| {r['family']} | {r['arch']} | {r['params']:,} | {r['steps']['stage1']} / {r['steps']['stage2']} | "
                 f"{fl['stage1']:.4f} / {fl['stage2'] if fl['stage2'] is None else round(fl['stage2'], 4)} | {r['seconds']} |")
    open(os.path.join(a.out, "fit_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--family")
    ap.add_argument("--arch", default="set", choices=["set", "mean"])
    ap.add_argument("--ep1", type=float, default=6.0)
    ap.add_argument("--ep2", type=float, default=2.0)
    ap.add_argument("--max1", type=int, default=6000)
    ap.add_argument("--max2", type=int, default=1500)
    ap.add_argument("--min1", type=int, default=1500)
    ap.add_argument("--min2", type=int, default=300)
    ap.add_argument("--no-folds", action="store_true")
    ap.add_argument("--s2-replay", action="store_true",
                    help="stage 2 batches: half rl rows, half complete stored rows (the refresh form)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--rel-scale", action="store_true", help="v3: improve value relative to the incumbent's level (model.Data)")
    ap.add_argument("--group-folds", action="store_true",
                    help="v3: folds hold out whole (source, problem) groups and whole RL sibling groups")
    a = ap.parse_args()
    if a.report:
        report(a)
    else:
        run_family(a)


if __name__ == "__main__":
    main()

"""cap4: fit the training-only value model V once, on CPU (coordinator 12-09; analysis/b27_eval_20261207/PLAN_cap4_20261209.md
(2) "Training-only value model V"). Run as a slurm CPU job, never on a login node.

Scope: method and data only.

  python scripts/fit_value.py --out <dir> [--workers 32]
     -> <dir>/value_model.json (dopt_rl/value.py GBDT + S_fit per cell), <dir>/fit_report.md, <dir>/fit_rows_by_cell.tsv

Data (train split only):
  rollouts   $R9/{cap1,cap2,cap3}/rollouts_gpg/step*/*.jsonl. A session log holds the restored prefix (decisions [0, at),
             header branch.at_decision) and the session's own decisions [at, end). The prefix records are history only; each
             own decision is one original transition and is a target once.
  cs3        $R9/pool_r3h_9b/episodes/*__cs3_qwen35_9b_merged__s*.jsonl, the stored cs3 episodes of train problems (pool build
             copies, cut at the first replay mismatch); every decision is an original transition.
Transitions: decisions taken at a held state with a feasible incumbent (dopt Episode.incumbent). Inputs: dopt_rl/value.py
raw_features of the pre-reply state (the same code the harness runs), with k_left / d_left = the label's window.
Rewards: r_t = U(after) - U(before) in the cell's reward unit (dopt_rl/reward.py: T4 ln-cost, so old linear-dollar T4 gains
are recomputed in log units; T1-T3 incumbent gain / s_P); unweighted. Cell = <family>|improve (T3 anchor starts count as T3).
Labels R^(k,d) for (k, d) in WINDOWS: from decision t, sum of .5^(charged calls since t) r over decisions t, t+1, ... until k
charged calls or d decisions have been made or the episode ends; an invalid reply at t has R = 0 (the actor credit's rule,
PLAN (2) Remark 1 item 4). A label is kept only when its window is observed to end (k calls, d decisions, or the episode's
terminal: budget used, stopped, failed, decision cap); a log that stops before that is censored and the label omitted. A window
that ends at its decision limit with 0 charged calls has gain 0 and is kept.
S_fit,cell = 95th percentile of the positive kept labels of the cell over its own j = 1 windows (CELL_WINDOWS; 1.0 if none
is positive). Target y = R / S_fit,cell; the four gain inputs are divided by the same S_fit (value.feature_matrix).
Model: squared-error gradient boosting (Friedman 2001, Algorithm 2 with shrinkage), depth-4 trees on 64-bin histograms,
fixed settings HP. The deployed model is fitted on all rows; the report gives explained variance overall and within problem
on out-of-fold predictions of 5 folds by problem (each row predicted by a model that never saw its problem).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from dopt_rl.reward import INVALID  # noqa: E402
from dopt_rl.value import FEATURES, Walker, feature_matrix  # noqa: E402

R9 = "/project/community/wxu2/dopt_b1_9b"
GAMMA_V = 0.5
# (k, d) windows of a j = 1 row: [2, 3] cells leave 1-2 calls and 2 decisions, T2's [3, 5] leaves 2-3 calls and 4 decisions
WINDOWS = ((1, 2), (2, 2), (2, 4), (3, 4))
CELL_WINDOWS = {"T1|improve": ((1, 2), (2, 2)), "T3|improve": ((1, 2), (2, 2)), "T4|improve": ((1, 2), (2, 2)),
                "T2|improve": ((2, 4), (3, 4))}
HP = {"n_trees": 400, "lr": 0.05, "depth": 4, "min_leaf": 200, "l2": 1.0, "subsample": 0.8, "n_bins": 64, "seed": 0}
N_FOLDS = 5


def _sp_table():
    sp = {}
    with open(os.path.join(R9, "pool_r3h_9b", "pool.jsonl"), encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            sp[e["problem_id"]] = float(e["s_P"])
    return sp


SP = None


def _init():
    global SP
    SP = _sp_table()


def one(args):
    """All kept (transition, window) rows of one log: list of (problem_id, cell, k, d, R, raw features)."""
    src, path = args
    try:
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        h = recs[0]
        if h.get("type") != "header" or (h.get("split") not in (None, "train")):
            return {"rows": [], "skip": "split"}
        p = h["problem"]
        pid = h.get("problem_id") or p.get("problem_id")
        sP = SP.get(pid)
        if sP is None:
            return {"rows": [], "skip": "no s_P"}
        fam = str(h["family"])[:2]
        cell = f"{fam}|improve"
        at = int((h.get("branch") or {}).get("at_decision", 0)) if src == "rollout" else 0
        sup = [r["node"] for r in recs if r.get("type") == "supplied" and r.get("node")]
        decs = [r for r in recs if r.get("type") == "decision"]
        foot = next((r for r in recs if r.get("type") == "footer"), None)
        B = int(h.get("budget_B") or p.get("budget_B"))
        maxd = int(h.get("max_decisions") or 3 * B)
        # held states and per-decision rewards in the cell's unit
        w = Walker(dict(p, budget_B=B), sP, cell)
        for n in sup:
            w.supplied(n)
        feats, U_before, calls_before, kinds, charged = [], [], [], [], []
        for d in decs:
            feats.append(w.features())
            U_before.append(w.U)
            calls_before.append(w.calls)
            kinds.append((d.get("outcome") or {}).get("kind"))
            w.decision(d)
            charged.append(w.calls - calls_before[-1])
        U_after = U_before[1:] + [w.U]
        rew = [0.0 if (ub is None or ua is None) else max(0.0, ua - ub) for ub, ua in zip(U_before, U_after)]
        terminal = (w.calls >= B or len(decs) >= maxd
                    or bool(foot and (foot.get("stopped") or foot.get("failed")))
                    or (bool(decs) and kinds[-1] == "stop"))
        rows = []
        for t in range(at, len(decs)):
            f = feats[t]
            if f is None or kinds[t] == "stop":
                continue                                   # no feasible incumbent before the reply
            for k, dd in WINDOWS:
                if kinds[t] in INVALID:
                    rows.append((pid, cell, k, dd, 0.0, f))
                    continue
                R, nc, nd, ended = 0.0, 0, 0, False
                for t2 in range(t, len(decs)):
                    R += GAMMA_V ** (calls_before[t2] - calls_before[t]) * rew[t2]
                    nc += charged[t2]
                    nd += 1
                    if nc >= k or nd >= dd:
                        ended = True
                        break
                if not ended and terminal:
                    ended = True                           # the episode itself ended inside the window
                if ended:
                    rows.append((pid, cell, k, dd, R, f))
        return {"rows": rows}
    except Exception as e:  # noqa: BLE001
        return {"rows": [], "err": f"{path}: {e!r}"[:400]}


# ── gradient boosting (squared error) ─────────────────────────────────────────────────────────────────────────
def _bin(X, n_bins):
    edges, Xb = [], np.empty(X.shape, dtype=np.uint8)
    for f in range(X.shape[1]):
        qs = np.unique(np.quantile(X[:, f], np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
        edges.append(qs)
        Xb[:, f] = np.searchsorted(qs, X[:, f], side="left")     # x <= qs[b]  <=>  bin <= b
    return edges, Xb


def _tree(Xb, edges, g, w, rows, hp):
    """One regression tree on residuals g[rows] with row weights w (mean 1); returns arrays f, t, l, r, v (f = -1: leaf)."""
    F = Xb.shape[1]
    nb = hp["n_bins"]
    nodes = []                                             # dicts: rows, depth

    def new(rr, depth):
        nodes.append({"rows": rr, "depth": depth, "f": -1, "t": 0.0, "l": -1, "r": -1,
                      "v": float((w[rr] * g[rr]).sum() / (w[rr].sum() + hp["l2"]))})
        return len(nodes) - 1

    stack = [new(rows, 0)]
    while stack:
        i = stack.pop()
        nd = nodes[i]
        rr = nd["rows"]
        n = len(rr)
        if nd["depth"] >= hp["depth"] or n < 2 * hp["min_leaf"]:
            continue
        gr, wr = g[rr] * w[rr], w[rr]
        S, Wt = gr.sum(), wr.sum()
        parent = S * S / (Wt + hp["l2"])
        best = (0.0, -1, -1)
        for f in range(F):
            xb = Xb[rr, f]
            sg = np.bincount(xb, weights=gr, minlength=nb)
            cn = np.bincount(xb, minlength=nb)
            cwb = np.bincount(xb, weights=wr, minlength=nb)
            cs, cc, cw = np.cumsum(sg)[:-1], np.cumsum(cn)[:-1], np.cumsum(cwb)[:-1]
            ok = (cc >= hp["min_leaf"]) & (n - cc >= hp["min_leaf"])
            if not ok.any():
                continue
            gain = cs ** 2 / (cw + hp["l2"]) + (S - cs) ** 2 / (Wt - cw + hp["l2"]) - parent
            gain[~ok] = -np.inf
            b = int(np.argmax(gain))
            if gain[b] > best[0] and b < len(edges[f]):
                best = (float(gain[b]), f, b)
        if best[1] < 0:
            continue
        _, f, b = best
        left = rr[Xb[rr, f] <= b]
        right = rr[Xb[rr, f] > b]
        nd["f"], nd["t"] = int(f), float(edges[f][b])
        nd["l"], nd["r"] = new(left, nd["depth"] + 1), new(right, nd["depth"] + 1)
        stack += [nd["l"], nd["r"]]
    return {"f": [n["f"] for n in nodes], "t": [n["t"] for n in nodes], "l": [n["l"] for n in nodes],
            "r": [n["r"] for n in nodes], "v": [n["v"] for n in nodes]}


def _apply(tree, X):
    f, t, l, r, v = (np.asarray(tree[k]) for k in ("f", "t", "l", "r", "v"))
    node = np.zeros(X.shape[0], dtype=np.int64)
    rows = np.arange(X.shape[0])
    while True:
        ff = f[node]
        inner = ff >= 0
        if not inner.any():
            return v[node]
        ri, ni = rows[inner], node[inner]
        node[ri] = np.where(X[ri, ff[inner]] <= t[ni], l[ni], r[ni])


def fit(X, y, hp, w=None):
    rng = np.random.default_rng(hp["seed"])
    edges, Xb = _bin(X, hp["n_bins"])
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64) / np.mean(w)
    init = float(np.sum(w * y) / np.sum(w))
    pred = np.full(len(y), init)
    trees = []
    for _m in range(hp["n_trees"]):
        g = y - pred
        rows = np.flatnonzero(rng.random(len(y)) < hp["subsample"])
        tr = _tree(Xb, edges, g, w, rows, hp)
        pred += hp["lr"] * _apply(tr, X)
        trees.append(tr)
    return {"features": list(FEATURES), "init": init, "lr": hp["lr"], "trees": trees}


def predict(model, X):
    out = np.full(X.shape[0], model["init"])
    for tr in model["trees"]:
        out += model["lr"] * _apply(tr, X)
    return out


def ev(y, yh, grp):
    """(overall, within-problem) explained variance."""
    res = y - yh
    ov = 1.0 - float(np.sum(res ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-300))
    gm_y, gm_r = defaultdict(list), defaultdict(list)
    for i, gname in enumerate(grp):
        gm_y[gname].append(i)
    num = den = 0.0
    for gname, ids in gm_y.items():
        ids = np.asarray(ids)
        yy, rr = y[ids], res[ids]
        num += float(np.sum((rr - rr.mean()) ** 2))
        den += float(np.sum((yy - yy.mean()) ** 2))
    return ov, (1.0 - num / den if den > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--stages", default="cap1,cap2,cap3")
    ap.add_argument("--balance", choices=("none", "cell"), default="none",
                    help="row weights: none, or cell = every cell's rows weigh equally in total (squared-error fit only)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    jobs = []
    steps_used = {}
    for st in a.stages.split(","):
        # only updates whose checkpoint was written (a running stage's current rollout may be incomplete)
        with open(os.path.join(R9, st, "ckpt_gpg", "latest_checkpointed_iteration.txt")) as f:
            last = int(f.read().strip())
        dirs = [d_ for d_ in sorted(glob.glob(os.path.join(R9, st, "rollouts_gpg", "step*")))
                if int(os.path.basename(d_)[4:]) <= last]
        steps_used[st] = [int(os.path.basename(d_)[4:]) for d_ in dirs]
        for d_ in dirs:
            jobs += [("rollout", p) for p in sorted(glob.glob(os.path.join(d_, "*.jsonl")))]
    print("steps used:", {k: (min(v), max(v), len(v)) for k, v in steps_used.items() if v}, flush=True)
    n_roll = len(jobs)
    cs3 = sorted(glob.glob(os.path.join(R9, "pool_r3h_9b", "episodes", "*__cs3_qwen35_9b_merged__s*.jsonl")))
    jobs += [("cs3", p) for p in cs3]
    print(f"files: rollouts {n_roll}, cs3 {len(cs3)}", flush=True)
    rows, errs, skips = [], [], defaultdict(int)
    src_rows = defaultdict(int)
    with Pool(a.workers, initializer=_init) as pool:
        for (src, _p), res in zip(jobs, pool.imap(one, jobs, chunksize=16)):
            if res.get("err"):
                errs.append(res["err"])
            if res.get("skip"):
                skips[res["skip"]] += 1
            rows += [r_ + (src,) for r_ in res["rows"]]
            src_rows[src] += len(res["rows"])
    print(f"rows {len(rows)} (rollout {src_rows['rollout']}, cs3 {src_rows['cs3']}), errors {len(errs)}, skips {dict(skips)}, "
          f"{time.time() - t0:.0f} s", flush=True)
    if errs:
        print("first errors:", *errs[:5], sep="\n  ", flush=True)
    pid = [r_[0] for r_ in rows]
    cell = [r_[1] for r_ in rows]
    kk = np.array([r_[2] for r_ in rows])
    dd = np.array([r_[3] for r_ in rows])
    R = np.array([r_[4] for r_ in rows], dtype=np.float64)
    # S_fit per cell: p95 of positive labels on the cell's own j = 1 windows
    S_fit = {}
    for c_, wins in CELL_WINDOWS.items():
        m = np.array([cell[i] == c_ and (int(kk[i]), int(dd[i])) in wins and R[i] > 0 for i in range(len(rows))])
        S_fit[c_] = float(np.percentile(R[m], 95)) if m.any() else 1.0
    sf = np.array([S_fit.get(c_, 1.0) for c_ in cell])
    y = R / sf
    X = feature_matrix([r_[5] for r_ in rows], kk, dd, sf)
    ncell = defaultdict(int)
    for c_ in cell:
        ncell[c_] += 1
    wt = (np.array([1.0 / ncell[c_] for c_ in cell]) if a.balance == "cell" else np.ones(len(cell)))
    print("S_fit", S_fit, flush=True)
    # out-of-fold predictions, folds by problem
    probs = sorted(set(pid))
    order = sorted(probs, key=lambda q: hashlib.sha1(q.encode()).hexdigest())
    fold_of = {q: i % N_FOLDS for i, q in enumerate(order)}
    fold = np.array([fold_of[q] for q in pid])
    oof = np.zeros(len(y))
    for k_ in range(N_FOLDS):
        tr, te = fold != k_, fold == k_
        mdl = fit(X[tr], y[tr], HP, wt[tr])
        oof[te] = predict(mdl, X[te])
        print(f"fold {k_}: train {int(tr.sum())}, held out {int(te.sum())} rows, {time.time() - t0:.0f} s", flush=True)
    model = fit(X, y, HP, wt)
    model["S_fit"] = S_fit
    model["meta"] = {"hp": HP, "balance": a.balance, "windows": [list(w_) for w_ in WINDOWS], "cell_windows": {k: [list(w_) for w_ in v]
                     for k, v in CELL_WINDOWS.items()}, "gamma": GAMMA_V, "rows": len(rows),
                     "rows_rollout": src_rows["rollout"], "rows_cs3": src_rows["cs3"], "files_rollout": n_roll,
                     "files_cs3": len(cs3), "stages": a.stages, "problems": len(probs),
                     "steps_used": {k: [min(v), max(v), len(v)] for k, v in steps_used.items() if v},
                     "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "errors": len(errs)}
    with open(os.path.join(a.out, "value_model.json.tmp"), "w") as f:
        json.dump(model, f)
    os.replace(os.path.join(a.out, "value_model.json.tmp"), os.path.join(a.out, "value_model.json"))
    # report
    grp = np.array(pid)
    lines = ["# cap4 value model V: fit report", "",
             f"Fitted {time.strftime('%Y-%m-%d %H:%M')} by scripts/fit_value.py (impl_cap4). Rows = (transition, window) pairs "
             f"kept by the censoring rule; targets R^(k,d) / S_fit,cell (gamma .5). Held-out numbers: out-of-fold predictions, "
             f"{N_FOLDS} folds by problem ({len(probs)} problems). Deployed model: the same settings fitted on all rows.", "",
             f"Files: rollouts {n_roll} ({a.stages}; updates "
             f"{', '.join(f'{k} {min(v)}-{max(v)}' for k, v in steps_used.items() if v)}), cs3 episodes {len(cs3)}; "
             f"errors {len(errs)}; skipped {dict(skips)}.",
             f"Settings: {json.dumps(HP)}; row weights: {a.balance} (cell = each cell's rows weigh equally in total).", "",
             "| cell | rows | rows rollout-own | rows cs3 | transitions | S_fit | share R > 0 | EV overall | EV within problem "
             "| own j = 1 windows: rows | EV overall | EV within problem |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    src_arr = np.array([r_[6] for r_ in rows])
    cells_all = sorted(set(cell))
    own_wp = []
    for c_ in cells_all + ["all"]:
        m = np.array([True] * len(y)) if c_ == "all" else np.array([x == c_ for x in cell])
        o, w_ = ev(y[m], oof[m], grp[m])
        ntr = int(np.sum(m & (kk == 1) & (dd == 2)))
        if c_ in CELL_WINDOWS:
            mo = m & np.array([(int(k_), int(d_)) in CELL_WINDOWS[c_] for k_, d_ in zip(kk, dd)])
            oo, ow = ev(y[mo], oof[mo], grp[mo])
            own_wp.append(ow)
            own = f"{int(mo.sum())} | {oo:.3f} | {ow:.3f}"
        else:
            own = "- | - | -"
        lines.append(f"| {c_} | {int(m.sum())} | {int(np.sum(m & (src_arr == 'rollout')))} | "
                     f"{int(np.sum(m & (src_arr == 'cs3')))} | {ntr} | "
                     f"{'-' if c_ == 'all' else format(S_fit.get(c_, float('nan')), '.4g')} | "
                     f"{float(np.mean(R[m] > 0)):.3f} | {o:.3f} | {w_:.3f} | {own} |")
    lines += ["", f"Mean over the four improve cells of held-out EV within problem on their own j = 1 windows: "
              f"{float(np.mean(own_wp)):.4f}."]
    model["meta"]["ev_within_own_mean"] = float(np.mean(own_wp))
    with open(os.path.join(a.out, "value_model.json.tmp"), "w") as f:
        json.dump(model, f)
    os.replace(os.path.join(a.out, "value_model.json.tmp"), os.path.join(a.out, "value_model.json"))
    lines += ["", "transitions = rows with window (k, d) = (1, 2) (one per kept transition with that window observed).", "",
              "| window (k, d) | rows | mean y | EV overall | EV within problem |", "|---|---|---|---|---|"]
    for k_, d_ in WINDOWS:
        m = (kk == k_) & (dd == d_)
        if m.any():
            o, w_ = ev(y[m], oof[m], grp[m])
            lines.append(f"| ({k_}, {d_}) | {int(m.sum())} | {float(y[m].mean()):.4f} | {o:.3f} | {w_:.3f} |")
    lines += ["", f"Rows by source: rollout own decisions {src_rows['rollout']}, cs3 {src_rows['cs3']}.", ""]
    with open(os.path.join(a.out, "fit_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "fit_rows_by_cell.tsv"), "w") as f:
        f.write("cell\tk\td\trows\tpositive\tmean_R\tS_fit\n")
        for c_ in cells_all:
            for k_, d_ in WINDOWS:
                m = np.array([x == c_ for x in cell]) & (kk == k_) & (dd == d_)
                if m.any():
                    f.write(f"{c_}\t{k_}\t{d_}\t{int(m.sum())}\t{int((R[m] > 0).sum())}\t{float(R[m].mean()):.6g}\t"
                            f"{S_fit.get(c_, 1.0):.6g}\n")
    print("\n".join(lines), flush=True)
    print(f"done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

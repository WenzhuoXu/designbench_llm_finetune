"""Read-only readout (coordinator 12-09 14:08): the advantage each update gave a row, against the think tokens of that
row's response, per cell, for cap1 (updates 1-20), cap2 (21-44) and cap3 (45-, steps with a logged metrics line).

No model, no solver. Per own decision (the session's decisions after its branch point):
  r, u     the stage's own dopt_rl/reward.py call_reward on held states rebuilt from the logged solver results
           (supplied nodes + decision nodes; incumbent = best feasible objective, else min violation V), with the
           stage's call weight w(c) = .3 + .7 (41 - c) / 40 on the listed cells (harness_worker.py, c = ep.calls after
           the call = budget_B - remaining)
  c        counted calls of the session before the decision (budget_B - remaining of the previous decision, minus the
           count at the branch point)
  cell     family | phase0: anchor for a cap3 anchor start, else improve if the held state at the branch is feasible,
           else repair
  A        the stage's estimator (cap1: c over every j; cap2 / cap3: h, j = 0 rows only) with the per-cell divisor, clip
           reference and gain the update logged (dopt/adv_div/<cell>, dopt/adv_ref, dopt/adv_gain in train_gpg.log);
           split into the return part A_R = gain * clip(A_ret / div, +-ref) and the validity part A_V = u - b^u.
           A equals the stage's adv.py dopt_b1c_advantages output (checked per update).
  trained  |A| > ADV_TOL (trainer.py _balance_batch)
Validation per update against the logged rows_total, rows_trained, adv_abs_mean, adv_abs_mean_trained, r_mean,
invalid_frac.
"""
import glob
import gzip
import importlib.util
import inspect
import json
import math
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

R9 = "/project/community/wxu2/dopt_b1_9b"
OUT = os.path.join(R9, "readout_think")
# stage: (impl dir, estimator, gamma, gamma_cells, call_weight_cells); values from each stage's train_gpg.log config
# dump ('dopt': adv_version / gamma_cells; algorithm gamma) and impl_capN/configs/agent_loops_9b.yaml call_weight_cells
STAGES = {
    "cap1": ("impl_cap1", "c", 0.95, {}, []),
    "cap2": ("impl_cap2", "h", 0.95, {"T2|improve": 1.0}, ["T2|improve"]),
    "cap3": ("impl_cap3", "h", 0.95, {"T2|improve": 1.0, "T3|anchor": 1.0, "T4|improve": 1.0},
             ["T2|improve", "T3|anchor", "T4|improve"]),
}
NB = 300            # bootstrap resamples over sibling groups
RNG = np.random.default_rng(20261209)


def load(stage, name):
    p = os.path.join(R9, STAGES[stage][0], "dopt_rl", name + ".py")
    spec = importlib.util.spec_from_file_location(f"{stage}_{name}", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[f"{stage}_{name}"] = m       # dataclasses look the module up by name
    spec.loader.exec_module(m)
    return m


REW = {s: load(s, "reward") for s in STAGES}
HAS_CELL = {s: "cell" in inspect.signature(REW[s].call_reward).parameters for s in STAGES}
SP = {}
for _l in open(os.path.join(R9, "pool_r3h_9b", "pool.jsonl")):
    _e = json.loads(_l)
    SP[_e["problem_id"]] = float(_e["s_P"])
M_CAP = 1.0e3


def viol(res, n_c):
    cons = (res or {}).get("constraints") or []
    if not cons:
        return 0.0 if (res or {}).get("feasible") else n_c * math.log1p(M_CAP)
    v = 0.0
    for c in cons:
        m = c.get("margin")
        x = M_CAP if (m is None or not math.isfinite(float(m))) else min(max(0.0, -float(m)), M_CAP)
        v += math.log1p(x)
    return v


def held(nodes, direction, n_c):
    feas = [n["result"]["objective"] for n in nodes
            if n["result"].get("feasible") and n["result"].get("objective") is not None]
    if feas:
        return True, float(min(feas) if direction == "min" else max(feas))
    return False, float(min(viol(n["result"], n_c) for n in nodes))


def one(args):
    stage, path = args
    rw = REW[stage]
    try:
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        h = recs[0]
        p = h["problem"]
        br = h.get("branch") or {}
        at = int(br.get("at_decision", 0))
        direction = (p.get("objective") or {}).get("direction", "min")
        n_c = len(p.get("constraints") or [])
        B = int(h["budget_B"])
        fam = str(h["family"])[:2]
        sP = SP[h["problem_id"]]
        nodes = [r["node"] for r in recs if r.get("type") == "supplied" and r.get("node") and r["node"].get("result")]
        decs = [r for r in recs if r.get("type") == "decision"]
        for d in decs[:at]:
            if d.get("node") and d["node"].get("result"):
                nodes.append(d["node"])
        bf, bv = held(nodes, direction, n_c)
        phase0 = "anchor" if "__cap3_anchor" in str(br.get("from_episode", "")) else ("improve" if bf else "repair")
        cell = f"{fam}|{phase0}"
        calls0 = (B - int(decs[at - 1]["remaining"])) if at > 0 else 0
        step = int(os.path.basename(os.path.dirname(path))[4:])
        cw = STAGES[stage][4]
        rows, cb, foreign = [], calls0, 0
        for jj, d in enumerate(decs[at:]):
            o = d.get("outcome") or {}
            k = o.get("kind")
            if d.get("node") and d["node"].get("result"):
                nodes.append(d["node"])
            af, av = held(nodes, direction, n_c)
            rem = d.get("remaining")
            ca = (B - int(rem)) if rem is not None else cb
            kw = {"cell": cell} if HAS_CELL[stage] else {}
            r, u = rw.call_reward(rw.HeldState(bf, bv), rw.HeldState(af, av), k, direction, sP, phase0, **kw)
            rr = r * (0.3 + 0.7 * (41 - ca) / 40.0) if (cell in cw and r != 0.0) else r
            rp = d.get("reply") or {}
            if (d.get("actor") or {}).get("checkpoint") != f"global_step_{step}":
                foreign += 1
            rows.append([jj, cb - calls0, ca, float(rr), float(r), float(u), str(k),
                         int(rp.get("think_tokens") or 0), str(rp.get("think_end"))])
            bf, bv, cb = af, av, ca
        base = os.path.basename(path)
        return {"stage": stage, "step": step, "uid": base.split("__s")[0], "sess": int(base.split("__s")[1][:-6]),
                "cell": cell, "rows": rows, "foreign": foreign}
    except Exception as e:  # noqa: BLE001
        return {"err": repr(e)[:300], "path": path}


def step_metrics(stage):
    """{step: {metric: value}} from the stage's train_gpg.log step lines."""
    out = {}
    num = re.compile(r"^(?:np\.\w+\()?([-+0-9.eE]+|nan|inf)\)?$")
    for line in open(os.path.join(R9, stage, "logs", "train_gpg.log"), encoding="utf-8", errors="replace"):
        i = line.find("step:")
        if i < 0 or " - " not in line[i:]:
            continue
        parts = line[i:].rstrip("\n").split(" - ")
        try:
            st = int(parts[0].split(":", 1)[1])
        except ValueError:
            continue
        d = {}
        for q in parts[1:]:
            if ":" not in q:
                continue
            k, v = q.split(":", 1)
            m = num.match(v.strip())
            if m:
                d[k.strip()] = float(m.group(1))
        if "dopt/rows_total" in d:
            out[st] = d
    return out


def adv_parts(uid, sess, j, c, r, u, cell, div, ref, gamma, omega, gain, branch_only, gamma_cells):
    """dopt_rl/adv.py dopt_b1c_advantages (up_cap None path) with the logged divisors / reference, returning the parts."""
    n = len(uid)
    A, AR, AV, aret = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    rows = defaultdict(dict)
    for i in range(n):
        rows[(uid[i], sess[i])][j[i]] = i
    by_uid = defaultdict(list)
    for (uu, s) in rows:
        by_uid[uu].append(s)
    for uu, sibs in by_uid.items():
        if len(sibs) < 2:
            continue
        rtg = {}
        for s in sibs:
            d = rows[(uu, s)]
            js = sorted(d)
            for a, t in enumerate(js):
                i = d[t]
                if u[i] < 0.0:
                    rtg[i] = 0.0
                    continue
                c0 = c[i]
                g = gamma if not gamma_cells else float(gamma_cells.get(cell[i], gamma))
                rtg[i] = float(sum(g ** max(0, c[d[t2]] - c0) * r[d[t2]] for t2 in js[a:]))
        T = max(max(rows[(uu, s)]) + 1 for s in sibs)
        if branch_only:
            T = min(T, 1)
        for t in range(T):
            pres = [s for s in sibs if t in rows[(uu, s)]]
            if len(pres) >= 2:
                bU_all = float(np.mean([u[rows[(uu, s)][t]] for s in pres]))
                m = float(np.mean([rtg[rows[(uu, s)][t]] for s in pres]))
            for s in pres:
                i = rows[(uu, s)][t]
                if len(pres) >= 2:
                    bU = bU_all
                    aret[i] = ((1.0 + omega) if t == 0 else 1.0) * (rtg[i] - m)
                else:
                    other = [u[x] for s2 in sibs if s2 != s for x in rows[(uu, s2)].values()]
                    bU = float(np.mean(other)) if other else u[i]
                x = aret[i] / div.get(cell[i], 1.0)
                if ref is not None:
                    x = min(max(x, -ref), ref)
                AR[i] = gain * x
                AV[i] = u[i] - bU
                A[i] = gain * x + (u[i] - bU)
    return A, AR, AV, aret


def rank(x):
    x = np.asarray(x, dtype=np.float64)
    o = np.argsort(x, kind="mergesort")
    _, inv, cnt = np.unique(x[o], return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    avg = (cum - cnt + cum - 1) / 2.0 + 1.0
    r = np.empty(len(x))
    r[o] = avg[inv]
    return r


def basic(a, t):
    """cov(a, t), Spearman rho, mean t for a > 0 and a < 0, their difference, n+, n-."""
    n = len(a)
    if n < 3:
        return [float("nan")] * 5 + [0, 0]
    cov = float(np.mean((a - a.mean()) * (t - t.mean())))
    ra, rt = rank(a), rank(t)
    sa, st = ra.std(), rt.std()
    rho = float(np.mean((ra - ra.mean()) * (rt - rt.mean())) / (sa * st)) if sa > 0 and st > 0 else float("nan")
    pos, neg = a > 0, a < 0
    tp = float(t[pos].mean()) if pos.any() else float("nan")
    tn = float(t[neg].mean()) if neg.any() else float("nan")
    return [cov, rho, tp, tn, tp - tn, int(pos.sum()), int(neg.sum())]


def boot(a, t, g):
    """basic() plus bootstrap SEs over sibling groups g (resampling whole groups)."""
    est = basic(a, t)
    if len(a) < 3:
        return est, [float("nan")] * 5
    ug, gi = np.unique(g, return_inverse=True)
    order = np.argsort(gi, kind="mergesort")
    cnt = np.bincount(gi)
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    vals = []
    for _ in range(NB):
        pick = RNG.integers(0, len(ug), len(ug))
        idx = np.concatenate([order[starts[k]:starts[k] + cnt[k]] for k in pick])
        vals.append(basic(a[idx], t[idx])[:5])
    v = np.array(vals, dtype=np.float64)
    return est, [float(np.nanstd(v[:, q], ddof=1)) for q in range(5)]


def fmt(x, nd=3):
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.{nd}f}" if abs(x) < 1e4 else f"{x:.0f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    allrows = []          # stage, step, uid, sess, j, c, c_abs, r, r_raw, u, kind, think, think_end, cell, A, AR, AV, aret
    val_lines = ["stage\tstep\trows_total(log/re)\trows_trained(log/re)\tadv_abs_mean(log/re)\t"
                 "adv_abs_mean_trained(log/re)\tr_mean(log/re)\tinvalid_frac(log/re)\tmax|A-adv.py|\tforeign\terrors\t"
                 "max|div_rebuilt-div_logged|\tref"]
    for stage in STAGES:
        impl, ver, gamma, gcells, _cw = STAGES[stage]
        mets = step_metrics(stage)
        steps = sorted(mets)
        # cap1's trainer logs no dopt/adv_ref: the S each update divided by is rebuilt backwards from the stage's final
        # adv_scale.json and the per-update ranges it folded in (AdvScale.update: S <- (1 - b) S + b range)
        S_before = {}
        if steps and not any("dopt/adv_ref" in mets[s_] for s_ in steps):
            st_ = json.load(open(os.path.join(R9, stage, "adv_scale.json")))
            b_ = float(st_.get("beta", 0.2))
            S_ = {k_: float(v_) for k_, v_ in st_["S"].items()}
            for s_ in sorted((int(x_) for x_ in st_["steps"] if int(x_) in mets), reverse=True):
                rg_ = {k_.split("dopt/adv_range/", 1)[1]: v_ for k_, v_ in mets[s_].items() if k_.startswith("dopt/adv_range/")}
                for k_, v_ in rg_.items():
                    S_[k_] = (S_[k_] - b_ * v_) / (1.0 - b_)
                S_before[s_] = dict(S_)
        files = []
        for st in steps:
            files += [(stage, f) for f in sorted(glob.glob(os.path.join(R9, stage, "rollouts_gpg", f"step{st:05d}", "*.jsonl")))]
        with Pool(nproc) as pl:
            res = pl.map(one, files, chunksize=16)
        errs = [x for x in res if "err" in x]
        advmod = load(stage, "adv")          # after the worker pool (adv.py imports torch)
        has_gc = "gamma_cells" in inspect.signature(advmod.dopt_b1c_advantages).parameters
        by_step = defaultdict(list)
        for x in res:
            if "err" not in x:
                by_step[x["step"]].append(x)
        for st in steps:
            M = mets[st]
            sess = by_step.get(st, [])
            U, S, J, C, CA, Rr, Rraw, Uu, K, TT, TE, CE = ([] for _ in range(12))
            foreign = 0
            for x in sess:
                foreign += x["foreign"]
                for row in x["rows"]:
                    jj, cc, ca, rr, rraw, uu, kk, tt, te = row
                    U.append(x["uid"]); S.append(x["sess"]); J.append(jj); C.append(cc); CA.append(ca)
                    Rr.append(rr); Rraw.append(rraw); Uu.append(uu); K.append(kk); TT.append(tt); TE.append(te)
                    CE.append(x["cell"])
            div = {k.split("dopt/adv_div/", 1)[1]: v for k, v in M.items() if k.startswith("dopt/adv_div/")}
            ref = M.get("dopt/adv_ref")
            gain = M.get("dopt/adv_gain", 1.0)
            div_check = ""
            if st in S_before:
                Sb = S_before[st]
                ref = advmod.scale_ref(Sb)
                div_re = advmod.scale_divisors(Sb)
                div_check = f"{max(abs(div_re.get(k_, 1.0) - v_) for k_, v_ in div.items()) if div else 0.0:.1e}"
                div = div_re
            bo = ver in ("c4", "h")
            A, AR, AV, aret = adv_parts(U, S, J, C, Rr, Uu, CE, div, ref, gamma, 1.0, gain, bo, gcells or None)
            # the stage's own estimator, divisors / reference as logged
            if st in S_before:
                S_arg = dict(S_before[st])           # the rebuilt S itself; the module's own scale functions
            else:
                S_arg = {"_": 1.0}
                advmod.scale_divisors = lambda _S, _d=div: dict(_d)
                advmod.scale_ref = lambda _S, _r=ref: _r
            kw = dict(gamma=gamma, omega=1.0, gain=gain, clip=True, branch_only=bo, up_cap=None,
                      min_rows=advmod.SCALE_MIN_ROWS_BRANCH if bo else advmod.SCALE_MIN_ROWS)
            if has_gc:
                kw["gamma_cells"] = gcells or None
            sig = inspect.signature(advmod.dopt_b1c_advantages).parameters
            if bo and "branch_only" not in sig:
                raise RuntimeError(f"{stage}: estimator {ver} but its adv.py has no branch_only")
            kw = {k_: v_ for k_, v_ in kw.items() if k_ in sig}      # cap1's adv.py: estimator c's arguments only
            A2, _rg, _ct = advmod.dopt_b1c_advantages(U, S, J, C, Rr, Uu, CE, S_arg, **kw)
            dmax = float(np.max(np.abs(A - A2))) if len(A) else 0.0
            tr = np.abs(A) > getattr(advmod, "ADV_TOL", 1e-12)
            rt = len(U)
            val_lines.append("\t".join([
                stage, str(st),
                f"{int(M.get('dopt/rows_total', -1))}/{rt}",
                f"{int(M.get('dopt/rows_trained', -1))}/{int(tr.sum())}",
                f"{M.get('dopt/adv_abs_mean', float('nan')):.6f}/{float(np.mean(np.abs(A))) if rt else float('nan'):.6f}",
                f"{M.get('dopt/adv_abs_mean_trained', float('nan')):.6f}/{float(np.mean(np.abs(A[tr]))) if tr.any() else float('nan'):.6f}",
                f"{M.get('dopt/r_mean', float('nan')):.6f}/{float(np.mean(Rr)) if rt else float('nan'):.6f}",
                f"{M.get('dopt/invalid_frac', float('nan')):.6f}/{float(np.mean(np.array(Uu) < 0)) if rt else float('nan'):.6f}",
                f"{dmax:.2e}", str(foreign), str(len([e for e in errs])), div_check, fmt(ref, 6) if ref else "-"]))
            for i in range(rt):
                allrows.append((stage, st, U[i], S[i], J[i], C[i], CA[i], Rr[i], Rraw[i], Uu[i], K[i], TT[i], TE[i],
                                CE[i], float(A[i]), float(AR[i]), float(AV[i]), float(aret[i])))
        print(stage, "steps", steps[0] if steps else None, "-", steps[-1] if steps else None, "files", len(files),
              "errors", len(errs), flush=True)
        for e in errs[:5]:
            print("  err", e, flush=True)

    with open(os.path.join(OUT, "validation.tsv"), "w") as f:
        f.write("\n".join(val_lines) + "\n")
    cols = ["stage", "step", "uid", "sess", "j", "c", "c_abs", "r", "r_raw", "u", "kind", "think_tokens", "think_end",
            "cell", "A", "A_R", "A_V", "A_ret"]
    with gzip.open(os.path.join(OUT, "rows.tsv.gz"), "wt") as f:
        f.write("\t".join(cols) + "\n")
        for row in allrows:
            f.write("\t".join(str(x) for x in row) + "\n")

    # ── tables ──
    stage_a = np.array([r_[0] for r_ in allrows])
    step_a = np.array([r_[1] for r_ in allrows])
    uid_a = np.array([f"{r_[0]}:{r_[1]}:{r_[2]}" for r_ in allrows])
    j_a = np.array([r_[4] for r_ in allrows])
    think = np.array([r_[11] for r_ in allrows], dtype=np.float64)
    tend = np.array([r_[12] for r_ in allrows])
    cell_a = np.array([r_[13] for r_ in allrows])
    A = np.array([r_[14] for r_ in allrows])
    AR = np.array([r_[15] for r_ in allrows])
    AV = np.array([r_[16] for r_ in allrows])
    tr = np.abs(A) > 1e-12

    # per update x cell (trained rows)
    lines = ["stage\tstep\tcell\tn_trained\tcov(A,think)\trho(A,think)\tthink|A>0\tthink|A<0\tdiff\tn_pos\tn_neg\t"
             "mean_A\tshare_A<0\tthink_mean\tbudget_frac"]
    for stage in STAGES:
        for st in sorted(set(step_a[stage_a == stage].tolist())):
            m0 = (stage_a == stage) & (step_a == st) & tr
            for cell in ["ALL"] + sorted(set(cell_a[m0].tolist())):
                m = m0 if cell == "ALL" else (m0 & (cell_a == cell))
                if not m.any():
                    continue
                b = basic(A[m], think[m])
                lines.append("\t".join([stage, str(st), cell, str(int(m.sum()))] + [fmt(x) for x in b] +
                                       [fmt(float(A[m].mean()), 4), fmt(float((A[m] < 0).mean())),
                                        fmt(float(think[m].mean()), 0), fmt(float((tend[m] == "budget").mean()))]))
    with open(os.path.join(OUT, "per_update_cell.tsv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # pooled per stage x cell, SE over sibling groups
    md = ["# Advantage vs think tokens, pooled per stage (trained rows, |A| > 1e-12)", "",
          "Source: rollouts_gpg logs of cap1 / cap2 / cap3; rewards from each stage's reward.py, advantages from each "
          "stage's adv.py with the divisors / clip reference / gain each update logged (think_adv.py). "
          "SE: bootstrap over sibling groups (uid of one update), 300 resamples. Validation per update in validation.tsv.", ""]

    def block(title, part, subset_name, extra_mask):
        md.append(f"## {title}")
        md.append("")
        md.append("| stage | cell | n | cov(A,think) (se) | rho (se) | think A>0 | think A<0 | diff (se) | n+ | n- |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for stage in STAGES:
            ms = (stage_a == stage) & tr & extra_mask
            for cell in ["ALL"] + sorted(set(cell_a[ms].tolist())):
                m = ms if cell == "ALL" else (ms & (cell_a == cell))
                if m.sum() < 3:
                    continue
                est, se = boot(part[m], think[m], uid_a[m])
                md.append(f"| {stage} | {cell} | {int(m.sum())} | {fmt(est[0], 1)} ({fmt(se[0], 1)}) | "
                          f"{fmt(est[1])} ({fmt(se[1])}) | {fmt(est[2], 0)} | {fmt(est[3], 0)} | "
                          f"{fmt(est[4], 0)} ({fmt(se[4], 0)}) | {est[5]} | {est[6]} |")
        md.append("")

    allm = np.ones(len(A), dtype=bool)
    block("1. Full advantage A", A, "all", allm)
    block("2a. Return part A_R = gain * clip(A_ret / div, +-ref)", AR, "all", allm)
    block("2b. Validity part A_V = u - b^u", AV, "all", allm)
    block("2c. A on rows whose thinking hit the budget (think_end = budget)", A, "budget", tend == "budget")
    block("2d. A on rows that closed on their own (think_end = closed)", A, "closed", tend == "closed")

    md.append("## 2e. Budget-hit vs closed rows: mean A, share A < 0 (trained rows)")
    md.append("")
    md.append("| stage | cell | n budget | mean A budget | share<0 budget | n closed | mean A closed | share<0 closed | n im_end |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for stage in STAGES:
        ms = (stage_a == stage) & tr
        for cell in ["ALL"] + sorted(set(cell_a[ms].tolist())):
            m = ms if cell == "ALL" else (ms & (cell_a == cell))
            mb, mc = m & (tend == "budget"), m & (tend == "closed")
            md.append(f"| {stage} | {cell} | {int(mb.sum())} | {fmt(float(A[mb].mean()) if mb.any() else float('nan'), 4)} | "
                      f"{fmt(float((A[mb] < 0).mean()) if mb.any() else float('nan'))} | {int(mc.sum())} | "
                      f"{fmt(float(A[mc].mean()) if mc.any() else float('nan'), 4)} | "
                      f"{fmt(float((A[mc] < 0).mean()) if mc.any() else float('nan'))} | {int((m & (tend == 'im_end')).sum())} |")
    md.append("")

    md.append("## 3. Mean advantage per cell and stage; zero within sibling groups?")
    md.append("")
    md.append("Group = one uid (sibling sessions of one prefix draw) in one update; group sum over its trained rows.")
    md.append("")
    md.append("| stage | cell | n trained | mean A | mean A_R | mean A_V | share A<0 | groups | mean group sum A | "
              "share groups abs(sum A) > 1e-9 | mean A all rows (j=0) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for stage in STAGES:
        ms = (stage_a == stage) & tr
        for cell in ["ALL"] + sorted(set(cell_a[ms].tolist())):
            m = ms if cell == "ALL" else (ms & (cell_a == cell))
            gs = defaultdict(float)
            for g_, a_ in zip(uid_a[m], A[m]):
                gs[g_] += a_
            gv = np.array(list(gs.values())) if gs else np.array([float("nan")])
            m0 = (stage_a == stage) & (j_a == 0) & ((cell_a == cell) if cell != "ALL" else True)
            md.append(f"| {stage} | {cell} | {int(m.sum())} | {fmt(float(A[m].mean()), 4)} | {fmt(float(AR[m].mean()), 4)} | "
                      f"{fmt(float(AV[m].mean()), 4)} | {fmt(float((A[m] < 0).mean()))} | {len(gs)} | "
                      f"{fmt(float(gv.mean()), 5)} | {fmt(float((np.abs(gv) > 1e-9).mean()))} | "
                      f"{fmt(float(A[m0].mean()) if m0.any() else float('nan'), 4)} |")
    md.append("")
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("done", len(allrows), "rows", flush=True)


if __name__ == "__main__":
    main()

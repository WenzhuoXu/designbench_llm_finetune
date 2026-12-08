"""Within-sibling-group effects of branch-decision features on call-1 reward (r1) and the 2-call return as trained
(R = sum gamma^c r, gamma .95 per counted call). Unit: sibling group (same start state, 4 branch decisions).

Binary feature x, outcome y: within estimator  b = sum(x~ y~) / sum(x~^2), x~ = x - group mean (rows with x defined);
for a 0/1 feature b is the (weighted) difference in y between siblings with and without x. se clustered by start state
(from_episode @ at_decision), CR1. Continuous features: also the mean within-group Spearman correlation (groups where x
and y both vary; average ranks for ties), se over start states.
Variance explained: R^2 of the pooled within regression of y~ on all features together (indicator blocks with one
reference level each), and the df-adjusted value.
Periods: r2a = run2 updates 1-20, r2b = run2 21-41, rk = run2k 25-39 (continued from run2 step 24, KL to merged_run3).

  python3 sib_analyse.py rows_run2.jsonl rows_run2k.jsonl OUT_PREFIX
"""
import collections
import json
import math
import sys

PERIODS = ("r2", "r2a", "r2b", "rk")
NPRIM = ((1, "1"), (3, "2-3"), (9, "4-9"))
STEP_EDGES = (0.02, 0.05, 0.10, 0.25, 0.50)
STEP_LABELS = ("<2%", "2-5%", "5-10%", "10-25%", "25-50%", ">=50%")
CONT = ("log_think", "n_prims", "log_step", "log_nchg")


def nb(n):
    if n <= 0:
        return "0"
    for e, lab in NPRIM:
        if n <= e:
            return lab
    return ">9"


def sb(x):
    if x is None:
        return "none"
    for e, lab in zip(STEP_EDGES, STEP_LABELS):
        if x < e:
            return lab
    return STEP_LABELS[-1]


def period_of(r):
    if r["run"] == "rk":
        return "rk"
    return "r2a" if r["step"] <= 20 else "r2b"


def feats(r, verbs_keep):
    f = r["feat"]
    ex = f.get("executed", 0)
    v = f.get("verb")
    vl = "none" if v is None else (v if v in verbs_keep else "other")
    d = {f"verb={x}": int(vl == x) for x in list(verbs_keep) + ["other", "none"]}
    d["bundle(>=2 prims)"] = int(f.get("n_prims", 0) >= 2)
    for lab in ("1", "2-3", "4-9", ">9"):
        d[f"prims={lab}"] = int(nb(f.get("n_prims", 0)) == lab)
    stl = sb(f.get("step_med")) if ex and f.get("n_cont", 0) else "none"
    for lab in STEP_LABELS:
        d[f"step={lab}"] = int(stl == lab) if ex and f.get("n_cont", 0) else None
    nch = f.get("n_changed", 0) if ex else 0
    for lab in ("1", "2-3", "4-9", ">9"):
        d[f"changed={lab}"] = int(nb(nch) == lab) if ex else None
    for k in ("topo", "material", "rotate"):
        d[f"{k} change"] = int(f.get(f"d_{k}", 0) > 0) if ex else None
    d["same param as previous move"] = f.get("same_param")
    d["reversed direction (same param)"] = f.get("reversed")
    d["same verb as previous move"] = f.get("same_verb")
    d["parent = incumbent"] = f.get("parent_inc")
    d["parent = latest node"] = f.get("parent_latest")
    d["revisit"] = f.get("revisit", 0)
    for k in ("refused", "malformed", "divergence"):
        d[f"kind={k}"] = int(f.get("kind") == k)
    d["not executed"] = int(not ex)
    d["forced close"] = f.get("forced", 0)
    d["think >= 4000"] = int(f.get("think", 0) >= 4000)
    d["log_think"] = math.log1p(f.get("think", 0))
    d["n_prims"] = f.get("n_prims", 0)
    d["log_step"] = math.log(f["step_med"]) if ex and f.get("step_med") else None
    d["log_nchg"] = math.log1p(nch) if ex else None
    return d


def within(groups, fname, yname):
    """groups: list of (cluster, [(x, y)]) -> b, se, n_groups_var, prevalence"""
    sxx = sxy = 0.0
    parts = []
    xs_all = []
    for cl, pts in groups:
        pts = [(x, y) for x, y in pts if x is not None]
        if len(pts) < 2:
            continue
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        xt = [p[0] - mx for p in pts]
        yt = [p[1] - my for p in pts]
        g = sum(a * a for a in xt)
        xs_all += [p[0] for p in pts]
        if g <= 0:
            continue
        sxx += g
        sxy += sum(a * b for a, b in zip(xt, yt))
        parts.append((cl, xt, yt))
    if sxx <= 0:
        return None
    b = sxy / sxx
    ec = collections.defaultdict(float)
    for cl, xt, yt in parts:
        ec[cl] += sum(a * (c - b * a) for a, c in zip(xt, yt))
    G = len(ec)
    v = sum(e * e for e in ec.values()) / (sxx * sxx) * (G / (G - 1) if G > 1 else 1.0)
    return {"b": b, "se": math.sqrt(v), "n_var": len(parts), "n_cl": G,
            "prev": sum(xs_all) / len(xs_all) if xs_all else None}


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(groups):
    per_cl = collections.defaultdict(list)
    for cl, pts in groups:
        pts = [(x, y) for x, y in pts if x is not None]
        if len(pts) < 3:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if len(set(xs)) < 2 or len(set(ys)) < 2:
            continue
        rx, ry = ranks(xs), ranks(ys)
        mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
        if den > 0:
            per_cl[cl].append(num / den)
    vals = [sum(v) / len(v) for v in per_cl.values()]
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))
    return {"rho": m, "se": sd / math.sqrt(len(vals)), "n": len(vals)}


def solve(A, bvec):
    n = len(A)
    M = [row[:] + [bvec[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            continue
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                fct = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= fct * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def r2_within(rows_by_group, names, yname):
    """pooled within regression of y~ on all features (missing -> 0)."""
    X, Y = [], []
    G = 0
    for rs in rows_by_group:
        if len(rs) < 2:
            continue
        G += 1
        xs = [[(r["_f"].get(n) or 0.0) for n in names] for r in rs]
        ys = [r[yname] for r in rs]
        mx = [sum(c) / len(c) for c in zip(*xs)]
        my = sum(ys) / len(ys)
        for x, y in zip(xs, ys):
            X.append([a - b for a, b in zip(x, mx)])
            Y.append(y - my)
    keep = [j for j in range(len(names)) if any(abs(x[j]) > 1e-12 for x in X)]
    X = [[x[j] for j in keep] for x in X]
    k = len(keep)
    XtX = [[0.0] * k for _ in range(k)]
    Xty = [0.0] * k
    for x, y in zip(X, Y):
        for i in range(k):
            xi = x[i]
            if xi == 0.0:
                continue
            Xty[i] += xi * y
            row = XtX[i]
            for j in range(k):
                row[j] += xi * x[j]
    ridge = 1e-9 * (sum(XtX[i][i] for i in range(k)) / max(k, 1))
    for i in range(k):
        XtX[i][i] += ridge
    b = solve(XtX, Xty)
    sst = sum(y * y for y in Y)
    ssr_expl = sum(bi * xy for bi, xy in zip(b, Xty))
    N = len(Y)
    r2 = ssr_expl / sst if sst > 0 else None
    dfr = N - G - k
    adj = 1 - (1 - r2) * (N - G) / dfr if (r2 is not None and dfr > 0) else None
    return {"r2": r2, "adj_r2": adj, "k": k, "N": N, "G": G}


def main():
    rows = [json.loads(l) for fn in sys.argv[1:3] for l in open(fn)]
    rows = [r for r in rows if "err" not in r]
    out_prefix = sys.argv[3]
    vcount = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["run"] == "r2":
            vcount[r["family"]][r["feat"].get("verb")] += 1
    verbs_keep = {}
    for fam, c in vcount.items():
        tot = sum(c.values())
        verbs_keep[fam] = [v for v, n in c.most_common() if v is not None and n / tot >= 0.03]
    for r in rows:
        r["_f"] = feats(r, verbs_keep[r["family"]])
        r["_p"] = period_of(r)
    res = {"verbs_keep": verbs_keep, "cells": {}}
    fnames = [k for k in rows[0]["_f"].keys()]
    for fam in sorted(verbs_keep):
        fn_fam = [k for k in fnames if not k.startswith("verb=")] + [f"verb={v}" for v in verbs_keep[fam]] + \
                 ["verb=other", "verb=none"]
        for ph in ("improve", "repair"):
            cell = {"base": {}, "feat": {}, "spear": {}, "r2": {}}
            for per in PERIODS:
                sel = [r for r in rows if r["family"] == fam and r["phase0"] == ph and
                       (r["_p"] == per or (per == "r2" and r["_p"] in ("r2a", "r2b")))]
                gb = collections.defaultdict(list)
                for r in sel:
                    gb[(r["run"], r["step"], r["uid"])].append(r)
                glist = list(gb.values())
                if not glist:
                    continue
                r1m = [sum(x["r1"] for x in g) / len(g) for g in glist]
                bm = [max(x["r1"] for x in g) - sum(x["r1"] for x in g) / len(g) for g in glist]
                cell["base"][per] = {"groups": len(glist), "rows": len(sel), "r1_mean": sum(r1m) / len(r1m),
                                     "best_minus_mean": sum(bm) / len(bm),
                                     "zero": sum(1 for x in sel if x["r1"] == 0) / len(sel),
                                     "tie": sum(1 for g in glist if len({round(x['r1'], 12) for x in g}) == 1) / len(glist),
                                     "R_mean": sum(x["R"] for x in sel) / len(sel)}
                for y in ("r1", "R"):
                    for fname in fn_fam:
                        grp = [(g[0]["start"] + "|" + g[0]["problem"], [(x["_f"].get(fname), x[y]) for x in g])
                               for g in glist]
                        w = within(grp, fname, y)
                        if w:
                            cell["feat"].setdefault(fname, {}).setdefault(per, {})[y] = w
                        if fname in CONT:
                            s = spearman(grp)
                            if s:
                                cell["spear"].setdefault(fname, {}).setdefault(per, {})[y] = s
                    if per not in ("r2", "rk"):
                        continue
                    names = [n for n in fn_fam if n not in ("verb=none", "prims=1", "changed=1", "step=<2%")
                             and n not in ("log_step", "log_nchg", "n_prims", "think >= 4000", "bundle(>=2 prims)",
                                           "not executed")]
                    if verbs_keep[fam]:
                        names = [n for n in names if n != f"verb={verbs_keep[fam][0]}"]
                    cell["r2"].setdefault(per, {})[y] = r2_within(glist, names, y)
            res["cells"][f"{fam}|{ph}"] = cell
    json.dump(res, open(out_prefix + ".json", "w"), indent=1)
    write_md(res, out_prefix + ".md")


def f3(x, nd=3):
    return "–" if x is None else f"{x:+.{nd}f}"


def cellfmt(w, y="r1", nd=4):
    if not w or y not in w:
        return "–"
    return f"{w[y]['b']:+.{nd}f} ({w[y]['se']:.{nd}f})"


def write_md(res, path):
    L = ["# Within-sibling-group effects of branch-decision features, run2 (1-41) and run2k (25-39)", "",
         "b = within-group difference in outcome for siblings with vs without the feature (outcome units: improve = "
         "objective gain / s_P; repair = 0.5 x violation reduction + 0.5 on reaching feasibility), se clustered by start "
         "state. r1 = call-1 reward; R = 2-call return as trained (gamma .95). r2 = run2 1-41, r2a = 1-20, r2b = 21-41, "
         "rk = run2k 25-39. prev = share of decisions with the feature (run2). n = groups where siblings differ on the "
         "feature (run2). * = |b/se| >= 2 in r2 and the same sign in r2a, r2b and rk.", ""]
    for key, c in res["cells"].items():
        L += [f"## {key}", ""]
        L += ["| period | groups | r1 mean | best-of-4 minus mean | r1 = 0 | groups tied | R mean | R^2 within (r1) | adj | "
              "R^2 within (R) | adj | features |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        def g3(d, k):
            return "–" if d.get(k) is None else f"{d[k]:.3f}"

        for per, b in c["base"].items():
            r1 = c["r2"].get(per, {}).get("r1") or {}
            rR = c["r2"].get(per, {}).get("R") or {}
            L.append(f"| {per} | {b['groups']} | {b['r1_mean']:.4f} | {b['best_minus_mean']:.4f} | {b['zero']:.2f} | "
                     f"{b['tie']:.2f} | {b['R_mean']:.4f} | {g3(r1, 'r2')} | {g3(r1, 'adj_r2')} | "
                     f"{g3(rR, 'r2')} | {g3(rR, 'adj_r2')} | {r1.get('k', '–')} |")
        L += ["", "| feature | prev | n | b r1, r2 | b R, r2 | b r1, r2a | b r1, r2b | b r1, rk | |",
              "|---|---|---|---|---|---|---|---|---|"]
        rows = []
        for fname, d in c["feat"].items():
            a = d.get("r2", {})
            if not a or "r1" not in a:
                continue
            prev = a["r1"]["prev"]
            if fname in CONT:
                prev_s = "cont"
            else:
                if prev is None or prev < 0.02 or a["r1"]["n_var"] < 20:
                    continue
                prev_s = f"{prev:.3f}"
            t = a["r1"]["b"] / a["r1"]["se"] if a["r1"]["se"] > 0 else 0
            sgn = [d.get(p, {}).get("r1", {}).get("b") for p in ("r2a", "r2b", "rk")]
            cons = abs(t) >= 2 and all(s is not None and (s > 0) == (a["r1"]["b"] > 0) for s in sgn)
            rows.append((-abs(t), f"| {fname} | {prev_s} | {a['r1']['n_var']} | {cellfmt(a)} | {cellfmt(a, 'R')} | "
                                  f"{cellfmt(d.get('r2a'))} | {cellfmt(d.get('r2b'))} | {cellfmt(d.get('rk'))} | "
                                  f"{'*' if cons else ''} |"))
        L += [r for _, r in sorted(rows)]
        L += ["", "| continuous feature | Spearman r1, r2 (se, groups) | r2a | r2b | rk | Spearman R, r2 |",
              "|---|---|---|---|---|---|"]
        for fname, d in c["spear"].items():
            def sp(per, y="r1"):
                s = d.get(per, {}).get(y)
                return "–" if not s else f"{s['rho']:+.3f} ({s['se']:.3f}, {s['n']})"
            L.append(f"| {fname} | {sp('r2')} | {sp('r2a')} | {sp('r2b')} | {sp('rk')} | {sp('r2', 'R')} |")
        L.append("")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

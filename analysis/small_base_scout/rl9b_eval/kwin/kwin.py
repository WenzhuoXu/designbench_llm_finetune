"""How much of a state's gain to the end of the episode arrives in the next k calls (coordinator 12-07 17:40).

Scope: method and data only. CPU, existing full 40-call episodes, no generation.

  extract  PYTHONPATH=<dir with dopt/score.py> python kwin.py extract --set NAME=MODEL=GLOB ... \
               --problems FILE ... --units T1=..,T2=.. --out SERIES.jsonl
  report   python kwin.py report --series SERIES.jsonl ... --within MODEL=SET,SET ... --out PREFIX

extract, per episode and charged call c = 1..B (B = 40; calls after an early end carry nothing):
  r_c   reward.py (r3h) call_reward from the held state before and after the call, every quantity a
        harness quantity: held state = best feasible incumbent over supplied + evaluated designs, else
        min over held designs of V(d) = sum_c log1p(min(max(0, -margin_c), M_CAP));
        infeasible -> infeasible  C_P * (V_before - V_after)
        infeasible -> feasible    C_P * V_before + C_F
        feasible   -> feasible    C_O * max(0, objective gain) / s_P   (s_P = reward.py objective_scale)
  dq_c  q[c] - q[c-1] at the scale of record (dopt.score.trajectory with the problems files' witnesses)
  feas  held state feasible after c calls (c = 0..B)
report, for t in 0,5,..,30 and k in 1,2,4,8, with x_c = r_c or dq_c, plain (w = 1) or S-weighted
(w_c = 0.3 + 0.7 (B - c + 1) / B, a q gain's weight in S_B):
  G_k(t) = sum_{c=t+1..t+k} w_c x_c,  G_end(t) = sum_{c=t+1..B} w_c x_c,  rest = G_end - G_k
  R2       corr(G_k, G_end)^2 across episodes (one-regressor least squares)
  rho      corr(G_k, rest)
  share    mean over episodes with G_end > 0 of G_k / G_end; also sum G_k / sum G_end
  sp       Spearman versions of both correlations (reward units have a heavy upper tail)
  within   the same two correlations on G - (mean of G over the problem's episodes in the within sets),
           problems with >= 2 episodes there (2 episodes: the correlation of the differences)
  lag L    corr(x_c, x_{c+L}) over c = 1..B-L pooled over episodes, raw and with each episode's mean removed
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

C_P, C_F, C_O, M_CAP = 0.5, 0.5, 1.0, 1.0e3
TS = (0, 5, 10, 15, 20, 25, 30)
KS = (1, 2, 4, 8)
LAGS = (1, 2, 4, 8)
FAMS = ("T1", "T2", "T3", "T4", "all")
UNITS = ("r", "rS", "q", "qS")


# ---------------------------------------------------------------- extract

def read_eps(path):
    eps, cur = [], None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                cur = None
                continue
            if r.get("type") == "header":
                cur = [r]
                eps.append(cur)
            elif cur is not None:
                cur.append(r)
    return eps


def viol(res, n_c):
    cons = res.get("constraints") or []
    if not cons:
        return 0.0 if res.get("feasible") else n_c * math.log1p(M_CAP)
    v = 0.0
    for c in cons:
        m = c.get("margin")
        x = M_CAP if m is None else -float(m)
        x = M_CAP if not math.isfinite(x) else min(max(0.0, x), M_CAP)
        v += math.log1p(x)
    return v


def objective_scale(problem, unit):
    cands = [problem.get("reading0")] + [e.get("reading") for e in (problem.get("prior_evals") or [])]
    for rd in cands:
        f = ((rd or {}).get("result") or {}).get("objective")
        if f is not None and math.isfinite(f) and f != 0.0:
            return abs(float(f)), "design0"
    return float(unit), "family_unit"


class Held:
    def __init__(self, direction, n_c):
        self.d, self.n_c = direction, n_c
        self.inc, self.vmin = None, math.inf

    def add(self, res):
        if res.get("feasible") and res.get("objective") is not None:
            o = float(res["objective"])
            if self.inc is None or (o < self.inc if self.d == "min" else o > self.inc):
                self.inc = o
        self.vmin = min(self.vmin, viol(res, self.n_c))

    def state(self):
        return (True, self.inc) if self.inc is not None else (False, self.vmin)


def reward(before, after, direction, s_p):
    if not before[0]:
        if after[0]:
            return C_P * before[1] + C_F
        return C_P * max(0.0, before[1] - after[1])
    gain = (before[1] - after[1]) if direction == "min" else (after[1] - before[1])
    return C_O * max(0.0, gain) / s_p


def series(recs, src, units, trajectory):
    h, foot = recs[0], recs[-1]
    if h.get("type") != "header":
        return None
    if foot.get("type") == "footer":
        if foot.get("failed"):
            return None
    else:                   # pool copies carry no footer: complete if B calls were charged or the episode stopped
        decs = [r for r in recs if r.get("type") == "decision"]
        n_ch = sum(1 for r in decs if r["outcome"]["charged"])
        if n_ch < int(h["budget_B"]) and not any(r["outcome"]["kind"] == "stop" for r in decs):
            return None
    pid = h["problem_id"]
    fam = pid.split("_")[0]
    p = dict(h["problem"])
    if src is not None:
        p["witnesses_private"] = src["witnesses_private"]
        p["objective"] = dict(src["objective"])
    if "witnesses_private" not in p:
        return None
    d = p["objective"]["direction"]
    s_p, s_src = objective_scale(src or p, units[fam])
    B = int(h["budget_B"])
    held = Held(d, len(p.get("constraints") or []))
    for r in recs:
        if r.get("type") == "supplied":
            held.add(r["node"]["result"])
    rs, feas = [], [held.state()[0]]
    calls = 0
    for r in recs:
        if r.get("type") != "decision" or not r["outcome"]["charged"]:
            continue
        calls += 1
        if calls > B:
            break
        before = held.state()
        if r["outcome"]["kind"] in ("solve", "divergence", "archive") and r.get("node"):
            held.add(r["node"]["result"])
        after = held.state()
        rs.append(reward(before, after, d, s_p))
        feas.append(after[0])
    while len(rs) < B:
        rs.append(0.0)
        feas.append(feas[-1])
    tr = trajectory([dict(h, problem=p)] + recs[1:])
    q = tr["q"][:B + 1]
    return {"pid": pid, "fam": fam, "seed": h.get("seed"), "B": B, "s_P": s_p, "s_P_src": s_src,
            "calls_used": min(calls, B), "r": rs, "dq": [q[c] - q[c - 1] for c in range(1, B + 1)],
            "q0": q[0], "feas": feas}


def cmd_extract(a):
    from dopt.score import trajectory
    prob = {}
    for fn in a.problems:
        with open(fn, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    p = json.loads(line)
                    prob[p["problem_id"]] = p
    units = {k: float(v) for k, v in (x.split("=") for x in a.units.split(","))}
    n = defaultdict(int)
    with open(a.out, "w", encoding="utf-8") as out:
        for spec in a.set:
            name, model, pat = spec.split("=", 2)
            seen = set()
            files = sorted(glob.glob(pat))
            for path in files:
                for recs in read_eps(path):
                    pid = recs[0].get("problem_id")
                    s = series(recs, prob.get(pid), units, trajectory)
                    if s is None:
                        n[name + ":skipped"] += 1
                        continue
                    key = (s["pid"], s["seed"])
                    if key in seen:
                        n[name + ":duplicate"] += 1
                        continue
                    seen.add(key)
                    s.update({"set": name, "model": model, "file": os.path.basename(path)})
                    out.write(json.dumps(s) + "\n")
                    n[name] += 1
            n[name + ":files"] = len(files)
    print(json.dumps(dict(n), indent=1))


# ---------------------------------------------------------------- report

def corr(x, y):
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 1e-24 or syy <= 1e-24:
        return None
    return sxy / math.sqrt(sxx * syy)


def corr0(x, y):
    """Correlation of already-centred values (within-problem residuals)."""
    if len(x) < 3:
        return None
    sxy = sum(a * b for a, b in zip(x, y))
    sxx = sum(a * a for a in x)
    syy = sum(b * b for b in y)
    if sxx <= 1e-24 or syy <= 1e-24:
        return None
    return sxy / math.sqrt(sxx * syy)


def ranks(x):
    """Average ranks (ties share their mean rank)."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for m in range(i, j + 1):
            r[order[m]] = (i + j) / 2.0
        i = j + 1
    return r


def spear(x, y):
    return corr(ranks(x), ranks(y))


def xs(s, unit):
    B = s["B"]
    base = s["r"] if unit in ("r", "rS") else s["dq"]
    if unit.endswith("S"):
        return [(0.3 + 0.7 * (B - c + 1) / B) * base[c - 1] for c in range(1, B + 1)]
    return list(base)


def gk(x, t, k):
    return sum(x[t:t + k])


def block(eps, unit, t, k):
    G = [gk(xs(s, unit), t, k) for s in eps]
    E = [gk(xs(s, unit), t, len(s["r"])) for s in eps]
    R = [e - g for g, e in zip(G, E)]
    c = corr(G, E)
    pos = [(g, e) for g, e in zip(G, E) if e > 1e-12]
    se = sum(E)
    return {"n": len(eps), "n_pos": len(pos), "R2": None if c is None else c * c, "rho": corr(G, R),
            "sp": spear(G, E), "sp_rho": spear(G, R),
            "share": (sum(g / e for g, e in pos) / len(pos)) if pos else None,
            "share_sum": (sum(G) / se) if se > 1e-12 else None,
            "mean_Gk": sum(G) / len(G) if G else None, "mean_Gend": se / len(E) if E else None}


def within(eps, unit, t, k):
    by = defaultdict(list)
    for s in eps:
        by[s["pid"]].append(s)
    rg, re_, rr = [], [], []
    npb = 0
    for pid, ss in by.items():
        if len(ss) < 2:
            continue
        npb += 1
        G = [gk(xs(s, unit), t, k) for s in ss]
        E = [gk(xs(s, unit), t, len(s["r"])) for s in ss]
        R = [e - g for g, e in zip(G, E)]
        mg, me, mr = sum(G) / len(G), sum(E) / len(E), sum(R) / len(R)
        rg += [g - mg for g in G]
        re_ += [e - me for e in E]
        rr += [r - mr for r in R]
    c = corr0(rg, re_)
    return {"problems": npb, "n": len(rg), "R2": None if c is None else c * c, "rho": corr0(rg, rr),
            "sp": spear(rg, re_) if len(rg) >= 3 else None, "sp_rho": spear(rg, rr) if len(rg) >= 3 else None}


def lags(eps, unit):
    out = {}
    for L in LAGS:
        a, b, a0, b0 = [], [], [], []
        for s in eps:
            x = xs(s, unit)
            m = sum(x) / len(x)
            for c in range(len(x) - L):
                a.append(x[c])
                b.append(x[c + L])
                a0.append(x[c] - m)
                b0.append(x[c + L] - m)
        out[L] = {"raw": corr(a, b), "demeaned": corr(a0, b0), "spearman": spear(a, b), "pairs": len(a)}
    return out


def fam_sel(eps, fam):
    return [s for s in eps if fam == "all" or s["fam"] == fam]


def f3(x):
    return "–" if x is None else f"{x:.2f}"


def cmd_report(a):
    eps = []
    for fn in a.series:
        with open(fn, encoding="utf-8") as fh:
            eps += [json.loads(l) for l in fh if l.strip()]
    wsets = {}
    for w in a.within:
        m, sets = w.split("=")
        wsets[m] = set(sets.split(","))
    models = sorted({s["model"] for s in eps})
    res = {"counts": defaultdict(int), "between": {}, "within": {}, "lag": {}, "phase": {}}
    for s in eps:
        res["counts"][f"{s['model']}:{s['set']}:{s['fam']}"] += 1
    for m in models:
        E = [s for s in eps if s["model"] == m]
        W = [s for s in E if s["set"] in wsets.get(m, set())]
        for u in UNITS:
            for fam in FAMS:
                Ef, Wf = fam_sel(E, fam), fam_sel(W, fam)
                for t in TS:
                    for k in KS:
                        key = f"{m}|{u}|{fam}|{t}|{k}"
                        res["between"][key] = block(Ef, u, t, k)
                        res["within"][key] = within(Wf, u, t, k)
                        if fam == "all":
                            for ph, sel in (("improve", True), ("repair", False)):
                                Ep = [s for s in Ef if s["feas"][t] == sel]
                                res["phase"][f"{key}|{ph}"] = block(Ep, u, t, k)
                if u in ("r", "q"):
                    res["lag"][f"{m}|{u}|{fam}"] = lags(Ef, u)
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, models, a.out + ".md")


def write_md(res, models, path):
    B, W, P = res["between"], res["within"], res["phase"]
    L = ["# Return window: share of G_end(t) carried by G_k(t) (coordinator 12-07 17:40)", "",
         "Cells: R2 of G_end on G_k / corr(G_k, G_end - G_k) / Spearman(G_k, G_end) / Spearman(G_k, G_end - G_k) / "
         "mean share G_k/G_end (episodes with G_end > 0); within cells drop the share. "
         "Between = across episodes; within = residuals from the problem's mean over its episodes in the within "
         "sets.", "", "## Episode counts", ""]
    for k, v in sorted(res["counts"].items()):
        L.append(f"- {k}: {v}")
    L.append("")
    for m in models:
        for u in UNITS:
            L += [f"## {m}, unit {u}", "", "| fam | t | n | n G_end>0 | k=1 | k=2 | k=4 | k=8 | within k=1 | "
                  "within k=2 | within k=4 | within k=8 | share_sum k=1/2/4/8 |", "|" + "---|" * 13]
            for fam in FAMS:
                for t in TS:
                    b = [B[f"{m}|{u}|{fam}|{t}|{k}"] for k in KS]
                    w = [W[f"{m}|{u}|{fam}|{t}|{k}"] for k in KS]
                    cells = [f"{f3(x['R2'])} / {f3(x['rho'])} / {f3(x['sp'])} / {f3(x['sp_rho'])} / "
                             f"{f3(x['share'])}" for x in b]
                    wc = [f"{f3(x['R2'])} / {f3(x['rho'])} / {f3(x['sp'])} / {f3(x['sp_rho'])}" for x in w]
                    ss = "/".join(f3(x["share_sum"]) for x in b)
                    L.append(f"| {fam} | {t} | {b[0]['n']} | {b[0]['n_pos']} | " + " | ".join(cells) + " | "
                             + " | ".join(wc) + f" | {ss} |")
            L += ["", f"Within-problem n (problems / episodes) at t = 0: "
                  + ", ".join(f"{fam} {W[f'{m}|{u}|{fam}|0|1']['problems']}/{W[f'{m}|{u}|{fam}|0|1']['n']}"
                              for fam in FAMS), ""]
            L += [f"### {m}, unit {u}, all families, by phase at t", "",
                  "| phase | t | n | n G_end>0 | k=1 | k=2 | k=4 | k=8 |", "|---|---|---|---|---|---|---|---|"]
            for ph in ("improve", "repair"):
                for t in TS:
                    b = [P[f"{m}|{u}|all|{t}|{k}|{ph}"] for k in KS]
                    L.append(f"| {ph} | {t} | {b[0]['n']} | {b[0]['n_pos']} | "
                             + " | ".join(f"{f3(x['R2'])} / {f3(x['rho'])} / {f3(x['sp'])} / {f3(x['sp_rho'])} / "
                                          f"{f3(x['share'])}" for x in b) + " |")
            L.append("")
        L += [f"## {m}, lag correlations of single-call values (raw / episode-demeaned / Spearman raw)", "",
              "| unit | fam | lag 1 | lag 2 | lag 4 | lag 8 |", "|---|---|---|---|---|---|"]
        for u in ("r", "q"):
            for fam in FAMS:
                lg = res["lag"][f"{m}|{u}|{fam}"]
                L.append(f"| {u} | {fam} | " + " | ".join(f"{f3(lg[x]['raw'])} / {f3(lg[x]['demeaned'])} / {f3(lg[x]['spearman'])}"
                                                          for x in LAGS) + " |")
        L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--set", action="append", required=True)
    e.add_argument("--problems", action="append", required=True)
    e.add_argument("--units", required=True)
    e.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--series", action="append", required=True)
    r.add_argument("--within", action="append", default=[])
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_extract(a) if a.cmd == "extract" else cmd_report(a)


if __name__ == "__main__":
    main()

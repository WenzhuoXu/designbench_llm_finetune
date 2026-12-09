"""Readout item 4 (coordinator 12-09 14:35): sibling returns of the target cells, from rows.tsv.gz (think_adv.py).
cap2 T2|improve (steps 21-44), cap3 T4|improve and T3|anchor (45 onward). Appends section 4 to report.md.

Per session (one sibling): r per decision is the weighted per-call reward the update used (rows.tsv.gz column r);
a charged call is a decision after which the session's call count rose (c of the next decision, or c_abs for the last);
call index = c + 1. G = sum of r over the session (its weighted return over up to 5 charged calls); rtg0 = the j = 0
reward-to-go the estimator contrasts (gamma 1 for these cells): G, or 0 when the j = 0 reply is invalid (u < 0).
Group = the sibling sessions of one prefix draw (uid) in one update.
S_cell = the adv_scale range the update divided by, rebuilt backwards from <stage>/adv_scale.json and the per-update
ranges in train_gpg.log (AdvScale.update EMA, re-seeds at the recorded steps), checked against the logged adv_ref and
adv_div.
"""
import gzip
import json
import os
import re
from collections import defaultdict

import numpy as np

R9 = "/project/community/wxu2/dopt_b1_9b"
OUT = os.path.join(R9, "readout_think")
TARGETS = [("cap2", "T2|improve"), ("cap3", "T4|improve"), ("cap3", "T3|anchor")]
EPS = 1e-9


def step_metrics(stage):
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


def rebuild_S(stage, steps, mets):
    """{step: S used by that update} for the stage's steps, or (None, reason)."""
    st_ = json.load(open(os.path.join(R9, stage, "adv_scale.json")))
    b = float(st_.get("beta", 0.2))
    done = [int(x) for x in st_["steps"]]
    later = [x for x in done if x > max(steps)]
    if later:
        return None, f"adv_scale.json already holds update(s) {later} without a logged metrics line"
    S = {k: float(v) for k, v in st_["S"].items()}
    rs = {c: int(s) for c, s in (st_.get("reseeded") or {}).items()}
    rf = st_.get("reseed_from") or {}
    used = {}
    for t in sorted(steps, reverse=True):
        if t in done:
            rg = {k.split("dopt/adv_range/", 1)[1]: v for k, v in mets[t].items() if k.startswith("dopt/adv_range/")}
            for k, v in rg.items():
                S[k] = (S[k] - b * v) / (1.0 - b)
        used[t] = dict(S)
        for c, s in rs.items():
            if s == t:
                sc = (rf.get(c) or {}).get("S_carried")
                if sc is None:
                    S.pop(c, None)
                else:
                    S[c] = float(sc)
    return used, None


def main():
    cols = None
    rows = []
    with gzip.open(os.path.join(OUT, "rows.tsv.gz"), "rt") as f:
        for i, line in enumerate(f):
            x = line.rstrip("\n").split("\t")
            if i == 0:
                cols = {c: k for k, c in enumerate(x)}
                continue
            rows.append(x)
    md = ["## 4. Sibling returns of the target cells (cap2 T2|improve, cap3 T4|improve and T3|anchor)", "",
          "Per-call r = the weighted reward the update used; G = a sibling's return over its session (up to 5 charged "
          "calls); rtg0 = the j = 0 reward-to-go the estimator contrasts (G, or 0 when the j = 0 reply is invalid). "
          "Group = sibling sessions of one prefix draw in one update. S_cell = the adv_scale range the update divided by "
          "(rebuilt from adv_scale.json; check columns in 4d).", ""]
    mets_c, S_c = {}, {}
    for stage in sorted(set(s for s, _ in TARGETS)):
        mets_c[stage] = step_metrics(stage)
    for stage, cell in TARGETS:
        sel = [x for x in rows if x[cols["stage"]] == stage and x[cols["cell"]] == cell]
        steps = sorted(set(int(x[cols["step"]]) for x in sel))
        if stage not in S_c:
            allsteps = sorted(set(int(x[cols["step"]]) for x in rows if x[cols["stage"]] == stage))
            S_c[stage] = rebuild_S(stage, allsteps, mets_c[stage])
        sess = defaultdict(list)
        for x in sel:
            sess[(int(x[cols["step"]]), x[cols["uid"]], int(x[cols["sess"]]))].append(
                (int(x[cols["j"]]), int(x[cols["c"]]), int(x[cols["c_abs"]]), float(x[cols["r"]]), float(x[cols["r_raw"]]),
                 float(x[cols["u"]]), x[cols["kind"]]))
        S_rec = {}
        calls = []    # (step, call index, r, r_raw)
        nonch_r = 0
        for key, ds in sess.items():
            ds.sort()
            r1, rest, G = 0.0, 0.0, 0.0
            for q, d in enumerate(ds):
                j, c, ca, r, rraw, u, k = d
                if q + 1 < len(ds):
                    ch = ds[q + 1][1] - c
                else:
                    ch = ca - (ds[q - 1][2] if q > 0 else ca - 1 if k in ("solve", "divergence") else ca)
                G += r
                if ch >= 1:
                    calls.append((key[0], c + 1, r, rraw))
                    if c == 0:
                        r1 += r
                    else:
                        rest += r
                elif r != 0.0:
                    nonch_r += 1
            rtg0 = 0.0 if ds[0][5] < 0 else G
            S_rec[key] = (G, r1, rest, rtg0)
        groups = defaultdict(list)
        for (st, uid, s), v in S_rec.items():
            groups[(st, uid)].append(v)
        nG = len(S_rec)
        Gs = np.array([v[0] for v in S_rec.values()])
        rt = np.array([v[3] for v in S_rec.values()])
        ns = defaultdict(int)
        eqG = eqR = n4 = eq4G = eq4R = 0
        for g in groups.values():
            ns[len(g)] += 1
            a = np.array([v[0] for v in g])
            b = np.array([v[3] for v in g])
            e1 = len(g) >= 2 and float(np.max(np.abs(a - a.mean()))) <= EPS
            e2 = len(g) >= 2 and float(np.max(np.abs(b - b.mean()))) <= EPS
            eqG += e1
            eqR += e2
            if len(g) == 4:
                n4 += 1
                eq4G += e1
                eq4R += e2
        ng2 = sum(v for k, v in ns.items() if k >= 2)
        md += [f"### {stage} {cell}: updates {steps[0]}-{steps[-1]}, {nG} sessions, {len(groups)} groups "
               f"(siblings per group: {dict(sorted(ns.items()))})", "",
               "**4a. Zero returns, equal siblings**", "",
               "| quantity | value |", "|---|---|",
               f"| sessions with G = 0 | {np.mean(np.abs(Gs) <= EPS):.3f} |",
               f"| sessions with rtg0 = 0 | {np.mean(np.abs(rt) <= EPS):.3f} |",
               f"| groups of 4 with all four G equal | {eq4G / max(1, n4):.3f} ({eq4G} of {n4}) |",
               f"| groups of 4 with all four rtg0 equal (no contrast) | {eq4R / max(1, n4):.3f} ({eq4R} of {n4}) |",
               f"| groups of >= 2 with all G equal | {eqG / max(1, ng2):.3f} |",
               f"| groups of >= 2 with all rtg0 equal | {eqR / max(1, ng2):.3f} |",
               f"| decisions with r != 0 that are not charged calls | {nonch_r} |", ""]
        # 4b: within-group variance decomposition
        sxx = syy = sxy = sgg = sxg = 0.0
        for g in groups.values():
            if len(g) < 2:
                continue
            G_ = np.array([v[0] for v in g])
            x_ = np.array([v[1] for v in g])
            y_ = np.array([v[2] for v in g])
            G_, x_, y_ = G_ - G_.mean(), x_ - x_.mean(), y_ - y_.mean()
            sxx += float(x_ @ x_)
            syy += float(y_ @ y_)
            sxy += float(x_ @ y_)
            sgg += float(G_ @ G_)
            sxg += float(x_ @ G_)
        allx = np.array([v[1] for v in S_rec.values()])
        md += ["**4b. Between-sibling variance of G: first call vs calls 2-5 (pooled within groups)**", "",
               "| quantity | value |", "|---|---|",
               f"| within-group sum of squares of G | {sgg:.6g} |",
               f"| share from first call's reward, var(r1) / var(G) | {sxx / sgg if sgg else float('nan'):.3f} |",
               f"| share from calls 2-5, var(rest) / var(G) | {syy / sgg if sgg else float('nan'):.3f} |",
               f"| share from 2 cov(r1, rest) / var(G) | {2 * sxy / sgg if sgg else float('nan'):.3f} |",
               f"| within-group corr(r1, G) | {sxg / np.sqrt(sxx * sgg) if sxx > 0 and sgg > 0 else float('nan'):.3f} |",
               f"| corr(r1, G) over all sessions | {np.corrcoef(allx, Gs)[0, 1] if allx.std() > 0 and Gs.std() > 0 else float('nan'):.3f} |",
               ""]
        # 4c: per call index, first / last 6 updates
        md += ["**4c. Reward by call index (charged calls)**", "",
               "| updates | call | n | mean r (weighted) | mean r_raw | share r > 0 |", "|---|---|---|---|---|---|"]
        spans = [(steps[:6], f"{steps[0]}-{steps[min(5, len(steps) - 1)]}")]
        if len(steps) > 6:
            spans.append((steps[-6:], f"{steps[-6]}-{steps[-1]}"))
        for sp, lab in spans:
            sps = set(sp)
            for ci in [1, 2, 3, 4, 5, "all"]:
                cc = [x for x in calls if x[0] in sps and (ci == "all" or x[1] == ci)]
                if not cc:
                    continue
                rr = np.array([x[2] for x in cc])
                rw = np.array([x[3] for x in cc])
                md.append(f"| {lab} | {ci} | {len(cc)} | {rr.mean():.5f} | {rw.mean():.5f} | {np.mean(rw > 0):.3f} |")
        md.append("")
        # 4d: within-group range vs S_cell
        used, why = S_c[stage]
        md += ["**4d. Within-group range against the cell's adv_scale range S_cell**", ""]
        if used is None:
            md += [f"S_cell not rebuilt: {why}.", ""]
        else:
            chk = []
            for st in steps:
                Su = used[st]
                vals = [v for v in Su.values() if v > 0]
                ref = float(np.median(vals))
                lref = mets_c[stage][st].get("dopt/adv_ref")
                ldiv = mets_c[stage][st].get(f"dopt/adv_div/{cell}")
                chk.append((st, Su.get(cell), ref, lref, max(1.0, Su[cell] / ref) if Su.get(cell) else None, ldiv))
            dref = max((abs(c[2] - c[3]) for c in chk if c[3] is not None), default=float("nan"))
            ddiv = max((abs(c[4] - c[5]) for c in chk if c[4] is not None and c[5] is not None), default=float("nan"))
            rat_ret, rat_aret, zero = [], [], 0
            for (st, uid), g in groups.items():
                if len(g) < 2 or used[st].get(cell) is None:
                    continue
                Sc = used[st][cell]
                b = np.array([v[3] for v in g])
                rng = float(b.max() - b.min())
                zero += rng <= EPS
                rat_ret.append(rng / Sc)
                rat_aret.append(2.0 * rng / Sc)     # A_ret at j = 0 = (1 + omega)(rtg0 - mean), omega 1
            rr_, ra_ = np.array(rat_ret), np.array(rat_aret)
            nz = ra_[ra_ > EPS]
            Svals = [c[1] for c in chk if c[1] is not None]
            md += [f"S_cell over these updates: {min(Svals):.4f}-{max(Svals):.4f} (first {Svals[0]:.4f}, last {Svals[-1]:.4f}); "
                   f"rebuilt S vs log: max |ref - adv_ref| {dref:.1e}, max |div - adv_div/{cell}| {ddiv:.1e}.", "",
                   "| quantity | value |", "|---|---|",
                   f"| groups (>= 2 siblings) | {len(ra_)} |",
                   f"| groups with zero rtg0 range | {zero / max(1, len(ra_)):.3f} |",
                   f"| groups with A_ret range (= 2 x rtg0 range) < 0.1 S_cell | {np.mean(ra_ < 0.1):.3f} |",
                   f"| groups with rtg0 range < 0.1 S_cell | {np.mean(rr_ < 0.1):.3f} |",
                   f"| same, among groups with a non-zero range: A_ret range < 0.1 S_cell | {np.mean(nz < 0.1) if len(nz) else float('nan'):.3f} (of {len(nz)}) |",
                   f"| median A_ret range / S_cell (all groups; non-zero groups) | {np.median(ra_):.3f}; {np.median(nz) if len(nz) else float('nan'):.3f} |",
                   ""]
    with open(os.path.join(OUT, "report.md"), "a") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

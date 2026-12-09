"""Readout F4 (targeting) and F5 (end designs vs the stored witness designs), coordinator 12-08 19:50. Stored files only.

F4 uses only an element the stored parent result names:
  T3  the per-member table (diagnostics.native.members: id, nodes, kind, place, side, material, r, L, N, stress,
      FOS_yield, FOS_buckl), shown to the model; worst member = lowest governing FOS min(FOS_yield, FOS_buckl) among
      installed members; failing members = governing FOS < 1.5; max-deflection node = native.max_defl_node.
  T4  the Tj_<component> constraints (worst component = lowest margin among Tj_*) and native.region_max_c (hottest
      region = the highest region maximum temperature; region index row * grid_cols + col, named <col letter><row>).
  T1  the result names specs (gain, UGF, PM, ...) and per-device operating points, but no binding device: not stored.
  T2  the result names CL / CM / thickness specs and the polar, no binding coefficient: not stored.
  Reference rate for "includes the worst element": k / n, k = elements of that kind the call changed (capped at n), n =
  elements of that kind in the parent (installed members, movable components, regions).
F5 end design = the best feasible design of the episode within B (charged solves and supplied nodes), compared with the
  problem file's witnesses (ordinary and better; on held-out v4.1 files the better is the record witness, on T2 held-out
  and on train the train-style one). Per design via the family env's own vector_space / to_vector:
  at bound = within 1% of the range (log range for log dims) of lo or hi, continuous dims only, T2 excluded (its vector
  bounds are design0 +- 0.25, not grammar bounds); T4 sheet thickness against the sheet material's own range.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import string
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from readout_f import diff, subs_of, isnum, EPS, SMALL  # noqa: E402

FOS_MIN = 1.5


def med(x):
    x = [v for v in x if v is not None]
    return statistics.median(x) if x else None


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def g(x, n=3, sign=False):
    if x is None:
        return "–"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


# ------------------------------------------------------------------ F4

def t3_targets(res, pdes):
    nat = ((res or {}).get("diagnostics") or {}).get("native") or {}
    rows = nat.get("members")
    if not rows:
        return None
    gov = {}
    for (m, a, b, kind, place, where, mt, r, L, Nk, sg, fy, fb) in rows:
        vals = [v for v in (fy, fb) if isnum(v)]
        if vals:
            gov[int(m)] = min(vals)
    if not gov:
        return None
    worst = min(gov, key=gov.get)
    joint_node = {}
    M = len(pdes["r"])
    for row in nat.get("nodes") or []:
        joint_node[int(row[1]) - M] = int(row[0])
    return {"gov": gov, "worst": worst, "failing": {m for m, v in gov.items() if v < FOS_MIN},
            "maxdefl_node": nat.get("max_defl_node"), "joint_node": joint_node}


def t4_targets(res, prob):
    nat = ((res or {}).get("diagnostics") or {}).get("native") or {}
    tj = {c["name"][3:]: c["margin"] for c in (res or {}).get("constraints") or [] if str(c["name"]).startswith("Tj_")}
    rm = nat.get("region_max_c")
    if not tj or not rm:
        return None
    nc = int(prob["spec"]["grid_cols"])
    hot = max(range(len(rm)), key=lambda i: rm[i])
    hot_name = string.ascii_uppercase[hot % nc] + str(hot // nc + 1)
    bind = min(((c["name"], c["margin"]) for c in res["constraints"]), key=lambda t: t[1])[0]
    return {"worst": min(tj, key=tj.get), "hot": hot_name, "n_comp": len(tj), "n_reg": len(rm), "binding": bind}


def walk(fn):
    from dopt.replay import read_log
    recs = read_log(fn)[0]
    return recs


def f4_rows(fn, prob, set_name, policy, B):
    recs = walk(fn)
    fam = prob["problem_id"][:2]
    d = prob["objective"]["direction"]
    nodes = {}
    for r in recs:
        if r.get("type") == "supplied":
            nodes[r["node"]["id"]] = r["node"]
    out, calls, best = [], 0, None   # best: (feasible incumbent objective) for phase
    for r in recs:
        if r.get("type") == "supplied":
            res = r["node"]["result"]
            if res and res.get("feasible"):
                o = res["objective"]
                best = o if best is None or (o < best if d == "min" else o > best) else best
    for r in recs:
        if r.get("type") != "decision":
            continue
        o = r["outcome"]
        if not o.get("charged"):
            continue
        calls += 1
        if calls > B:
            break
        node = r.get("node") if o["kind"] in ("solve", "divergence", "archive") else None
        par_id = o.get("parent") if o.get("parent") is not None else (r.get("parsed") or {}).get("parent")
        parent = nodes.get(par_id)
        group = "repair" if best is None else "improve"
        res = node.get("result") if node else None
        if node is not None:
            nodes[node["id"]] = node
        hit = False
        if res and res.get("feasible"):
            ob = res["objective"]
            if best is None or (ob < best - EPS * max(1, abs(best)) if d == "min" else ob > best + EPS * max(1, abs(best))):
                hit = True
                best = ob
        if node is None or parent is None or not parent.get("result"):
            continue
        dd = diff(fam, parent["design"], node["design"])
        row = {"set": set_name, "policy": policy, "fam": fam, "group": group, "hit": hit, "call": calls}
        if fam == "T3":
            t = t3_targets(parent["result"], parent["design"])
            if t is None:
                continue
            inst = {m for m, a in enumerate(parent["design"]["installed"]) if a}
            mem = sorted({int(p[1]) for p in dd if p[0] in ("r", "mat", "installed") and int(p[1]) in inst})
            jts = sorted({int(p[1]) for p in dd if p[0] == "offset"})
            shrunk = [int(p[1]) for p, (x, y) in dd.items() if p[0] == "r" and int(p[1]) in t["gov"] and isnum(x)
                      and isnum(y) and y < x]
            grown = [int(p[1]) for p, (x, y) in dd.items() if p[0] == "r" and int(p[1]) in t["gov"] and isnum(x)
                     and isnum(y) and y > x]
            n = len(t["gov"])
            row.update({"kind": "member" if mem else ("joint" if jts else "other"), "k": len(mem), "n": n,
                        "incl_worst": t["worst"] in mem, "ref": min(1.0, len(mem) / n) if n else None,
                        "fail_share": (sum(1 for m in mem if m in t["failing"]) / len(mem)) if mem else None,
                        "fail_ref": len(t["failing"]) / n if n else None,
                        "fos_shrunk": [t["gov"][m] for m in shrunk], "fos_grown": [t["gov"][m] for m in grown],
                        "fos_all_med": med(list(t["gov"].values())),
                        "joint_at_maxdefl": (t["maxdefl_node"] in {t["joint_node"].get(j) for j in jts}) if jts else None,
                        "n_joints": len(t["joint_node"]), "k_joints": len(jts)})
        elif fam == "T4":
            t = t4_targets(parent["result"], prob)
            if t is None:
                continue
            comps = sorted({p[1] for p in dd if p[0] == "components"})
            cells = sorted({p[1] for p in dd if p[0] in ("k", "spreader")})
            row.update({"binding": t["binding"],
                        "comp": bool(comps), "incl_worst_comp": t["worst"] in comps if comps else None,
                        "ref_comp": min(1.0, len(comps) / t["n_comp"]) if comps else None,
                        "cell": bool(cells), "incl_hot": t["hot"] in cells if cells else None,
                        "ref_cell": min(1.0, len(cells) / t["n_reg"]) if cells else None})
        else:
            continue
        out.append(row)
    return out


def f4_agg(rows):
    L = ["## F4: targeting of the element the stored result names", "",
         "T1 and T2: not stored (their results name specs, not a binding element). Calls = charged calls with a design "
         "whose parent has a stored result. incl = the call changed the named element; ref = mean k / n (chance of "
         "including it when changing k of n at random); hit = the call improved the incumbent (repair: first feasible; "
         "improve: better objective). * = under %d." % SMALL, "",
         "### T3 member changes (r, material, installed state of installed members)", "",
         "| set | policy | group | calls | incl worst | ref | hit incl / not | share of changed members failing | failing "
         "share of members | median FOS shrunk / grown / all members |", "|---" * 10 + "|"]
    key = lambda r: (r["set"] != "train", r["set"], r["policy"], r["group"])
    pols = sorted({(r["set"], r["policy"]) for r in rows}, key=lambda t: (t[0] != "train", t))
    for st, pol in pols:
        for grp in ("repair", "improve"):
            rr = [r for r in rows if r["fam"] == "T3" and r["set"] == st and r["policy"] == pol and r["group"] == grp
                  and r["kind"] == "member"]
            if not rr:
                continue
            a = [r for r in rr if r["incl_worst"]]
            b = [r for r in rr if not r["incl_worst"]]
            hr = lambda x: (sum(1 for r in x if r["hit"]) / len(x)) if x else None
            L.append(f"| {st} | {pol} | {grp} | {len(rr)}{'*' if len(rr) < SMALL else ''} | {g(len(a) / len(rr), 2)} | "
                     f"{g(mean([r['ref'] for r in rr]), 2)} | {g(hr(a), 2)} ({len(a)}) / {g(hr(b), 2)} ({len(b)}) | "
                     f"{g(mean([r['fail_share'] for r in rr]), 2)} | {g(mean([r['fail_ref'] for r in rr]), 2)} | "
                     f"{g(med([v for r in rr for v in r['fos_shrunk']]), 2)} / "
                     f"{g(med([v for r in rr for v in r['fos_grown']]), 2)} / {g(med([r['fos_all_med'] for r in rr]), 2)} |")
    L += ["", "### T3 joint moves: share that move the joint at the stored max-deflection node", "",
          "| set | policy | group | calls | at max-deflection node | ref (k / free joints) | hit at / not |",
          "|---" * 7 + "|"]
    for st, pol in pols:
        for grp in ("repair", "improve"):
            rr = [r for r in rows if r["fam"] == "T3" and r["set"] == st and r["policy"] == pol and r["group"] == grp
                  and r.get("joint_at_maxdefl") is not None]
            if not rr:
                continue
            a = [r for r in rr if r["joint_at_maxdefl"]]
            b = [r for r in rr if not r["joint_at_maxdefl"]]
            hr = lambda x: (sum(1 for r in x if r["hit"]) / len(x)) if x else None
            L.append(f"| {st} | {pol} | {grp} | {len(rr)}{'*' if len(rr) < SMALL else ''} | {g(len(a) / len(rr), 2)} | "
                     f"{g(mean([min(1, r['k_joints'] / r['n_joints']) for r in rr if r['n_joints']]), 2)} | "
                     f"{g(hr(a), 2)} ({len(a)}) / {g(hr(b), 2)} ({len(b)}) |")
    L += ["", "### T4: component moves (PLACE / ROTATE) on the worst-Tj component; region changes (k, spreader) on the "
          "hottest region", "",
          "| set | policy | group | binding constraint (share of calls) | component calls | incl worst | ref | hit incl / "
          "not | region calls | incl hottest | ref | hit incl / not |", "|---" * 12 + "|"]
    for st, pol in pols:
        for grp in ("repair", "improve"):
            rr = [r for r in rows if r["fam"] == "T4" and r["set"] == st and r["policy"] == pol and r["group"] == grp]
            if not rr:
                continue
            bc = Counter("Tj" if r["binding"].startswith("Tj_") else r["binding"] for r in rr)
            cc = [r for r in rr if r["comp"]]
            rg = [r for r in rr if r["cell"]]
            hr = lambda x: (sum(1 for r in x if r["hit"]) / len(x)) if x else None
            ci = [r for r in cc if r["incl_worst_comp"]]
            cn = [r for r in cc if not r["incl_worst_comp"]]
            ri = [r for r in rg if r["incl_hot"]]
            rn = [r for r in rg if not r["incl_hot"]]
            L.append(f"| {st} | {pol} | {grp} | " + ", ".join(f"{k} {v / len(rr):.2f}" for k, v in bc.most_common(3))
                     + f" | {len(cc)}{'*' if len(cc) < SMALL else ''} | {g(len(ci) / len(cc), 2) if cc else '–'} | "
                       f"{g(mean([r['ref_comp'] for r in cc]), 2)} | {g(hr(ci), 2)} ({len(ci)}) / {g(hr(cn), 2)} ({len(cn)}) | "
                       f"{len(rg)}{'*' if len(rg) < SMALL else ''} | {g(len(ri) / len(rg), 2) if rg else '–'} | "
                       f"{g(mean([r['ref_cell'] for r in rg]), 2)} | {g(hr(ri), 2)} ({len(ri)}) / {g(hr(rn), 2)} ({len(rn)}) |")
    return L


# ------------------------------------------------------------------ F5

def end_design(fn, prob, B):
    recs = walk(fn)
    d = prob["objective"]["direction"]
    best, calls = None, 0
    def take(node):
        nonlocal best
        res = node.get("result")
        if res and res.get("feasible") and node.get("design") is not None:
            o = res["objective"]
            if best is None or (o < best[0] if d == "min" else o > best[0]):
                best = (o, node["design"])
    for r in recs:
        if r.get("type") == "supplied":
            take(r["node"])
        elif r.get("type") == "decision" and r["outcome"].get("charged"):
            calls += 1
            if calls > B:
                break
            if r.get("node") is not None and r["outcome"]["kind"] in ("solve", "archive"):
                take(r["node"])
    return best


def design_stats(fam, env, des):
    vs = env.vector_space(des)
    x = env.to_vector(des)
    s = {}
    at_lo = at_hi = ncont = 0
    if fam != "T2":
        for nm, lo, hi, kind, lg, v in zip(vs.names, vs.lo, vs.hi, vs.kinds, vs.log, x):
            if kind not in ("cont", "int"):
                continue
            if fam == "T4" and nm.endswith("_t"):
                continue
            if fam == "T4" and nm.endswith("_k"):
                continue
            ncont += 1
            if lg and lo > 0 and v > 0:
                span = math.log(hi / lo)
                a, b = math.log(v / lo) / span, math.log(hi / v) / span
            else:
                span = hi - lo
                a, b = (v - lo) / span, (hi - v) / span
            at_lo += a <= 0.01
            at_hi += b <= 0.01
        s["at_lo"], s["at_hi"], s["n_cont"] = at_lo, at_hi, ncont
    if fam == "T1":
        p = des["params"]
        for u in ("W", "L", "M"):
            vals = [float(v) for k, v in p.items() if f"_{u}_" in k]
            s[f"med_{u}"] = med(vals)
    elif fam == "T3":
        inst = [m for m, a in enumerate(des["installed"]) if a]
        s["n_installed"] = len(inst)
        mats = Counter(des["mat"][m] for m in inst)
        for k, v in mats.items():
            s[f"mat_{k}"] = v
        s["med_r"] = med([des["r"][m] for m in inst])
        s["n_offset_nonzero"] = sum(1 for o in des["offset"] for v in o if abs(float(v)) > 1e-9)
    elif fam == "T4":
        from dopt.families.t4_thermal.env import SHEETS
        sh = [v for v in des["spreader"].values() if v]
        s["n_sheets"] = len(sh)
        for k, v in Counter(str(v[0]) for v in sh).items():
            s[f"sheet_{k}"] = v
        s["med_sheet_t"] = med([float(v[1]) for v in sh])
        s["sheet_t_at_min"] = sum(1 for v in sh if float(v[1]) <= SHEETS[str(v[0])][2] * 1.01)
        s["sheet_t_at_max"] = sum(1 for v in sh if float(v[1]) >= SHEETS[str(v[0])][3] * 0.99)
        k0 = float(env.sp["k_board"])
        s["n_fill"] = sum(1 for v in des["k"].values() if float(v) > k0 * 1.001)
        s["n_rot"] = sum(1 for v in des["components"].values() if int(v[2]))
    return s


def distance(fam, env, a, b):
    """(mean per-dimension distance, share of dimensions that differ) between designs a and b over every dimension of
    the env's vector: continuous |ln| on log dims, |delta| / range otherwise (T2 |delta| in chord units); categorical and
    boolean dims count 1 when different. T4 sheet thickness is compared only where both designs have a sheet."""
    vs = env.vector_space(a)
    xa, xb = env.to_vector(a), env.to_vector(b)
    if len(xa) != len(xb):
        return None
    out, ndiff = [], 0
    names = list(vs.names)
    for j, (nm, lo, hi, kind, lg, u, v) in enumerate(zip(vs.names, vs.lo, vs.hi, vs.kinds, vs.log, xa, xb)):
        if fam == "T4" and nm.endswith("_t"):
            sa, sb = xa[j - 1], xb[j - 1]
            if int(sa) == 0 or int(sb) == 0:
                continue
        if kind in ("cat", "bool"):
            dv = float(int(u) != int(v))
        elif fam == "T2":
            dv = abs(u - v)
        elif lg and u > 0 and v > 0:
            dv = abs(math.log(u / v))
        elif hi > lo:
            dv = abs(u - v) / (hi - lo)
        else:
            continue
        out.append(dv)
        ndiff += abs(u - v) > 1e-9 * max(1.0, abs(u))
    return (mean(out), ndiff / len(out)) if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from readout_e import load_problems
    from dopt.families import make_env
    prob = load_problems(a.problems)
    f4, f5 = [], []
    envs = {}
    for spec in a.set:
        set_name, policy, pat, kind = spec.split("=")
        for fn in sorted(glob.glob(pat, recursive=True)):
            pid = os.path.basename(fn).split("__")[0]
            if pid not in prob:
                continue
            p = prob[pid]
            fam = pid[:2]
            B = int(p.get("budget_B") or 40)
            f4 += f4_rows(fn, p, set_name, policy, B)
            env = make_env(fam)
            env.load(p)
            e = end_design(fn, p, B)
            rec = {"set": set_name, "policy": policy, "fam": fam, "pid": pid, "feasible_end": e is not None}
            w = {k: v.get("design") for k, v in p["witnesses_private"].items() if isinstance(v, dict)}
            w["start"] = p.get("design0")
            if e is not None:
                rec["end"] = design_stats(fam, env, e[1])
                for wn in ("start", "better", "ordinary"):
                    if w.get(wn) is not None:
                        rec[f"dist_{wn}"] = distance(fam, env, e[1], w[wn])
            if w.get("start") is not None and w.get("better") is not None:
                rec["dist_start_better"] = distance(fam, env, w["start"], w["better"])
            for wn in ("start", "better", "ordinary"):
                if w.get(wn) is not None:
                    rec[wn] = design_stats(fam, env, w[wn])
            f5.append(rec)
    with open(a.out + "_f45.json", "w") as fh:
        json.dump({"f4": f4, "f5": f5}, fh)
    L = ["# Readout F4 / F5", ""] + f4_agg(f4) + [""]
    L += ["## F5: end designs (best feasible within B) vs the start design and the stored witness designs", "",
          "Medians over episodes with a feasible end (n); start / witness columns are medians over the same problems. "
          "at lo / at hi = continuous dims within 1% of their range (log range for log dims) of a bound (T4: positions "
          "only; T2: none, see header). dist X = mean per-dimension distance from the end design to X (|ln| on log dims, "
          "|delta| / range otherwise, T2 |delta| in chord; categorical / boolean dims 1 when different), with the share "
          "of dimensions that differ in brackets; start->better = the same between the start design and the better "
          "witness.", ""]
    sides = ("end", "start", "better", "ordinary")
    for fam in ("T1", "T2", "T3", "T4"):
        rr = [r for r in f5 if r["fam"] == fam]
        keys = sorted({k for r in rr for side in sides for k in (r.get(side) or {})} - {"n_cont"})
        L += [f"### {fam}", "", "| set | policy | n | dist start | dist better | dist ordinary | start->better | "
              + " | ".join(f"{k}: end / start / better / ordinary" for k in keys) + " |", "|---" * (7 + len(keys)) + "|"]
        pols = sorted({(r["set"], r["policy"]) for r in rr}, key=lambda t: (t[0] != "train", t))
        dd = lambda xs: "–" if not [x for x in xs if x] else (
            f"{g(med([x[0] for x in xs if x]), 3)} [{g(med([x[1] for x in xs if x]), 2)}]")
        for st, pol in pols:
            pr = [r for r in rr if r["set"] == st and r["policy"] == pol]
            fe = [r for r in pr if r["feasible_end"]]
            cells = []
            for k in keys:
                cells.append(" / ".join(g(med([(r.get(side) or {}).get(k, 0 if k.startswith(("mat_", "sheet_")) else None)
                                               for r in fe]), 2) for side in sides))
            L.append(f"| {st} | {pol} | {len(fe)} / {len(pr)} | {dd([r.get('dist_start') for r in fe])} | "
                     f"{dd([r.get('dist_better') for r in fe])} | {dd([r.get('dist_ordinary') for r in fe])} | "
                     f"{dd([r.get('dist_start_better') for r in fe])} | " + " | ".join(cells) + " |")
        L.append("")
    with open(a.out + "_f45.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(json.dumps({"f4_rows": len(f4), "f5_rows": len(f5)}))


if __name__ == "__main__":
    main()

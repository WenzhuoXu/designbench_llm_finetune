"""q_40 raw -> finished for criterion 2 (base lines + adopted finisher; finisher alone from design0).

usage: score_c2.py FAMILY PROBLEMS.jsonl LEADERS.json FIN_DIR TAG OUT.json
  FAMILY T1pub | T2pub : finishes FIN_DIR/<episode>__L<idx>.json (fin_fd.py)
  FAMILY T3 | T4       : finishes FIN_DIR/<problem_id>/<TAG>__<episode>.json (fin_t3f mode all / fin_t4 hw via r2_fin)

Rules are those of the file of record t4rev/finn/score_fin.py, applied to the final design only:
- q = dopt.score.q_of (imported, 12-27): 0 with no feasible design, 0.5 at the ordinary witness, 1 at `better`, linear or
  log (q_scale), with its non-finite, ordinary == better and log objective <= 0 cases.
- finished value: T1pub/T2pub the fin_fd objective when feasible; T4 end_format_r2 when feasible; T3 the unrounded end
  objective when feasible (the value FINISHER_T3 section 12 scores; the format write-out is kept beside it as fmt).
- a finish never replaces a design by a worse one; a refused or failed finish keeps the raw value.
- the final design is the last leader (the design held at call B). Episodes without a feasible design score 0.
- design0 entries (TAG d0): the raw design counts only if the finisher's own re-solve of the start finds it feasible.
T3 also gets q on level (a) (lowest finished value, FINISHER_T3 section 12), the reference of cs3's stored 0.928.
"""
import json, math, os, statistics, sys

try:
    from dopt.score import q_of as _dopt_q_of     # the harness on PYTHONPATH (drc /storage/wxu/dopt/repo/harness)
except ImportError:
    sys.exit("score_c2.py needs the dopt harness on PYTHONPATH (dopt.score.q_of)")

fam, probf, leadf, findir, tag, outf = sys.argv[1:7]
P = {}
for l in open(probf):
    r = json.loads(l)
    P[r["problem_id"]] = r
wit = lambda w: float(w["objective"]) if isinstance(w, dict) else float(w)
# FINISHER_T3_20261212.md section 12, column "level (a) kg" (= section 9 lowest finished value)
LEVEL_A = {"T3_bridge_0011": 553.50, "T3_bridge_0086": 681.84, "T3_bridge_0155": 763.97, "T3_bridge_0227": 424.47,
           "T3_cantilever_0118": 764.56, "T3_cantilever_0244": 825.18, "T3_cantilever_0259": 777.89,
           "T3_cantilever_0316": 1127.06, "T3_tower_0243": 562.64, "T3_tower_0333": 1053.61}


def q_of(obj, p, better=None):
    """dopt.score.q_of itself (coordinator 12-27 point 3: non-finite objective -> 0, ordinary == better -> 1 at or
    beyond the witness else .5, objective <= 0 on the log scale -> full or no credit by direction). `better` replaces
    witnesses_private.better (T3 level (a)). None = no feasible design."""
    if better is not None:
        p = dict(p, witnesses_private=dict(p["witnesses_private"], better={"objective": float(better)}))
    return _dopt_q_of(obj, obj is not None, p)


def finish(e, ld):
    """dict: start_feasible, start, fin (or None), code, calls fields"""
    if fam in ("T1pub", "T2pub"):
        f = os.path.join(findir, "%s__L%02d.json" % (e["episode"], ld["idx"]))
        if not os.path.exists(f):
            return {"code": "missing"}
        o = json.load(open(f))
        sf = o["code"] != "start_not_feasible"
        return {"start_feasible": sf, "start": o.get("start_objective"), "code": o["code"], "calls": int(o["calls"]),
                "fin": float(o["objective"]) if sf and o.get("feasible") and o.get("objective") is not None else None}
    f = os.path.join(findir, e["problem_id"], "%s__%s.json" % (tag, e["episode"]))
    if not os.path.exists(f):
        return {"code": "missing"}
    o = json.load(open(f))
    if o.get("error"):
        return {"code": "error: " + o["error"][:80]}
    st = o.get("start") or {}
    r = {"start_feasible": bool(st.get("feasible")), "start": st.get("objective"), "code": str(o.get("stop"))}
    if fam == "T4":
        ef = o.get("end_format_r2") or {}
        r.update(evals=o.get("evals"), family_solves=o.get("family_solves"), grads=o.get("grads"),
                 calls=int(o.get("evals") or 0) + int(o.get("family_solves") or 0),
                 fin=float(ef["objective"]) if ef.get("feasible") and ef.get("objective") is not None else None)
        if r["fin"] is None and o.get("end_design") is not None:
            r["code"] = "end_not_feasible_in_format"
    else:
        en, fm = o.get("end") or {}, o.get("end_format") or {}
        r.update(evals=o.get("evals"), outer=o.get("outer"), calls=int(o.get("evals") or 0),
                 fin=float(en["objective"]) if en.get("feasible") and en.get("objective") is not None else None,
                 fmt=float(fm["objective"]) if fm.get("feasible") and fm.get("objective") is not None else None)
    return r


rows = []
for e in json.load(open(leadf)):
    p = P[e["problem_id"]]
    mn = p["objective"]["direction"] == "min"
    row = {"episode": e["episode"], "problem_id": e["problem_id"], "seed": e.get("seed"), "n_leaders": len(e["leaders"]),
           "raw": None, "fin": None, "code": "no_feasible_design", "calls": None}
    if e["leaders"]:
        ld = e["leaders"][-1]
        f = finish(e, ld)
        raw = ld["objective"]
        if tag == "d0":                                   # design0: the solver's re-solve decides feasibility
            raw = f.get("start") if f.get("start_feasible") else None
        v = f.get("fin")
        code = f["code"]
        if raw is None:
            v = None
        elif v is not None and ((v > raw) if mn else (v < raw)):
            v, code = None, code + "+worse_than_start"
        row.update({k: f.get(k) for k in ("calls", "evals", "family_solves", "grads", "outer", "fmt") if k in f})
        row.update(raw=raw, fin=v if v is not None else raw, code=code, finish_improved=v is not None,
                   start_feasible=f.get("start_feasible"))
    row["q40_raw"], row["q40_fin"] = q_of(row["raw"], p), q_of(row["fin"], p)
    if fam == "T3":
        row["q40_raw_levela"], row["q40_fin_levela"] = (q_of(row["raw"], p, LEVEL_A[e["problem_id"]]),
                                                        q_of(row["fin"], p, LEVEL_A[e["problem_id"]]))
    rows.append(row)

mean = lambda xs: sum(xs) / len(xs) if xs else None


def se_over(key, by):
    g = {}
    for r in rows:
        g.setdefault(r[by], []).append(r[key])
    m = [mean(v) for v in g.values()]
    if len(m) < 2:
        return None
    mu = mean(m)
    return math.sqrt(sum((x - mu) ** 2 for x in m) / (len(m) - 1) / len(m))


S = {"family": fam, "tag": tag, "episodes": len(rows), "problems": len(set(r["problem_id"] for r in rows)),
     "episodes_with_feasible": sum(1 for r in rows if r["raw"] is not None)}
for k in ["q40_raw", "q40_fin"] + (["q40_raw_levela", "q40_fin_levela"] if fam == "T3" else []):
    S[k] = mean([r[k] for r in rows])
    S[k + "_se_problems"] = se_over(k, "problem_id")
    S[k + "_se_seeds"] = se_over(k, "seed") if tag != "d0" else None
fz = [r for r in rows if r["raw"] is not None]
S["codes"] = {}
for r in fz:
    S["codes"][r["code"]] = S["codes"].get(r["code"], 0) + 1
for k in ("calls", "evals", "family_solves", "grads", "outer"):
    xs = [r[k] for r in fz if r.get(k) is not None]
    if xs:
        S[k + "_mean"], S[k + "_median"] = mean(xs), statistics.median(xs)
for k in ("raw", "fin") + (("fmt",) if fam == "T3" else ()):
    xs = [r[k] for r in fz if r.get(k) is not None]
    S["objective_%s_median" % k] = statistics.median(xs) if xs else None
S["finishes_improved"] = sum(1 for r in fz if r.get("finish_improved"))
json.dump({"summary": S, "episodes": rows}, open(outf, "w"), indent=1)
print(json.dumps(S, indent=1))
for r in rows:
    print("%-48s q40 %.3f -> %.3f  obj %s -> %s  %s  calls %s" % (r["episode"], r["q40_raw"], r["q40_fin"], r["raw"], r["fin"],
                                                                   r["code"], r.get("calls")))

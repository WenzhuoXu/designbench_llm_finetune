"""Rule-based features of one design decision, computed from the logged action, the parent design and the
child design only (the reasoning text is never read). Pure Python; shared by the rollout extractor (Orchard)
and the held-out extractor (drc).

Step size per changed continuous leaf (the family's natural measure):
  T1 params.*                 |d| / max(|old|, |new|)      (sizes, multipliers, biases; 0 -> x counts 1)
  T2 upper[i] / lower[i]      |d| / mean |w| over the parent's 12 CST weights
  T3 r[i]                     |d| / max(|old|, |new|)
     offset[i][j]             |d| / Lc, Lc = spec pitch if given, else 1 m
     installed[i]             topology change (discrete);  mat[i]  material change (discrete)
  T4 components.U[0|1], sinks.S[0|1]   |d| / board width | height (parsed from the brief)
     components.U[2]          rotation (discrete);  spreader.X  None <-> set = topology change
     k.X                      |d| / max(|old|, |new|)
A decision's step size = median (and max) over its changed continuous leaves.
"""
from __future__ import annotations

import math
import re

INVALID = ("refused", "malformed", "unfinished")
C_P, C_F, C_O, M_CAP = 0.5, 0.5, 1.0, 1.0e3
GAMMA = 0.95
STEP_EDGES = (0.02, 0.05, 0.10, 0.25, 0.50)
STEP_LABELS = ("<2%", "2-5%", "5-10%", "10-25%", "25-50%", ">=50%")


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def flatten(o, path=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(flatten(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            out.update(flatten(v, f"{path}[{i}]"))
    else:
        out[path] = o
    return out


def step_bucket(x):
    if x is None:
        return "none"
    for e, lab in zip(STEP_EDGES, STEP_LABELS):
        if x < e:
            return lab
    return STEP_LABELS[-1]


def nbucket(n, edges=((1, "1"), (3, "2-3"), (9, "4-9"))):
    if n <= 0:
        return "0"
    for e, lab in edges:
        if n <= e:
            return lab
    return f">{edges[-1][0]}"


class FamilyScale:
    """Per-problem constants for the step measure."""

    def __init__(self, fam, problem):
        self.fam = fam
        self.board = None
        self.Lc = 1.0
        self.Lc_src = "1 m"
        if fam == "T4":
            m = re.search(r"(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\s*mm board", problem.get("brief_text") or "")
            self.board = (float(m.group(1)), float(m.group(2))) if m else (100.0, 100.0)
        if fam == "T3":
            sp = problem.get("spec") or {}
            for k in ("pitch", "bay", "bay_len", "panel"):
                if isnum(sp.get(k)) and sp[k] > 0:
                    self.Lc, self.Lc_src = float(sp[k]), k
                    break

    def classify(self, path, a, b, parent_flat):
        """-> ('cont', rel) | ('topo'|'material'|'rotate'|'other', None)"""
        f = self.fam
        if f == "T3":
            if path.startswith("installed"):
                return "topo", None
            if path.startswith("mat"):
                return "material", None
            if path.startswith("offset") and isnum(a) and isnum(b):
                return "cont", abs(b - a) / self.Lc
        if f == "T4":
            if path.startswith("spreader."):
                if (a is None) != (b is None):
                    return "topo", None
            m = re.match(r"(components|sinks)\.[^\[]+\[(\d)\]$", path)
            if m:
                i = int(m.group(2))
                if i == 2:
                    return "rotate", None
                if isnum(a) and isnum(b):
                    return "cont", abs(b - a) / self.board[i]
        if f == "T2" and re.match(r"(upper|lower)\[\d+\]$", path) and isnum(a) and isnum(b):
            ws = [abs(v) for k, v in parent_flat.items() if re.match(r"(upper|lower)\[\d+\]$", k) and isnum(v)]
            s = sum(ws) / len(ws) if ws and sum(ws) > 0 else 1.0
            return "cont", abs(b - a) / s
        if isnum(a) and isnum(b):
            den = max(abs(a), abs(b))
            return "cont", (abs(b - a) / den) if den > 0 else 0.0
        return "other", None


def design_diff(sc, pdes, cdes):
    pf, cf = flatten(pdes), flatten(cdes)
    keys = set(pf) | set(cf)
    rel, sign, disc = [], {}, {"topo": 0, "material": 0, "rotate": 0, "other": 0}
    n = 0
    for k in keys:
        a, b = pf.get(k), cf.get(k)
        if a == b:
            continue
        n += 1
        kind, r = sc.classify(k, a, b, pf)
        if kind == "cont":
            rel.append(r)
            if isnum(a) and isnum(b):
                sign[k] = 1 if b > a else -1
        else:
            disc[kind] += 1
    rel.sort()
    med = rel[len(rel) // 2] if len(rel) % 2 else (0.5 * (rel[len(rel) // 2 - 1] + rel[len(rel) // 2]) if rel else None)
    return {"n_changed": n, "n_cont": len(rel), "step_med": med, "step_max": rel[-1] if rel else None,
            "sign": sign, **{f"d_{k}": v for k, v in disc.items()}}


def prims_of(action):
    if isinstance(action, dict):
        return [x for x in action.get("bundle", []) if isinstance(x, list) and x]
    if isinstance(action, list) and action:
        return [action]
    return []


def primary_verb(prims):
    vs = [str(x[0]) for x in prims]
    if not vs:
        return None
    cnt = {}
    for v in vs:
        cnt[v] = cnt.get(v, 0) + 1
    return sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def better(a, b, direction):
    return a < b if direction == "min" else a > b


class NodeBook:
    """Nodes known before a decision: designs, results, incumbent, latest id."""

    def __init__(self, problem):
        self.dir = (problem.get("objective") or {}).get("direction", "min")
        self.nodes = {}
        self.keys = set()
        self.inc = None          # id of best feasible
        self.inc_obj = None
        self.latest = None

    def add(self, node):
        nid = node.get("id")
        if nid is None:
            return
        self.nodes[nid] = node
        if node.get("key"):
            self.keys.add(node["key"])
        self.latest = nid
        res = node.get("result") or {}
        o = res.get("objective")
        if res.get("feasible") and isnum(o) and (self.inc_obj is None or better(o, self.inc_obj, self.dir)):
            self.inc, self.inc_obj = nid, float(o)


def decision_features(fam, sc, book, dec, prev):
    o = dec.get("outcome") or {}
    rep = dec.get("reply") or {}
    prims = prims_of(o.get("action"))
    kind = o.get("kind")
    f = {"kind": kind, "charged": int(o.get("charged") or 0), "think": int(rep.get("think_tokens") or 0),
         "forced": 1 if rep.get("forced_close") else 0, "n_prims": len(prims), "verb": primary_verb(prims),
         "verbs": "+".join(sorted({str(x[0]) for x in prims})), "stop": 1 if (dec.get("parsed") or {}).get("stop") else 0,
         "phase": "improve" if book.inc is not None else "repair"}
    par = o.get("parent")
    f["parent_inc"] = None if book.inc is None or par is None else int(par == book.inc)
    f["parent_latest"] = None if par is None or book.latest is None else int(par == book.latest)
    node = dec.get("node")
    f["executed"] = 0
    f["revisit"] = 1 if kind == "revisit" else 0
    if node and node.get("design") is not None and par in book.nodes and book.nodes[par].get("design") is not None:
        d = design_diff(sc, book.nodes[par]["design"], node["design"])
        f["executed"] = 1
        if node.get("key") and node["key"] in book.keys:
            f["revisit"] = 1
        sign = d.pop("sign")
        f.update(d)
        f["_sign"] = sign
    if prev is not None and f["executed"]:
        po = prev.get("outcome") or {}
        pn = prev.get("node")
        pp = po.get("parent")
        f["same_verb"] = int(primary_verb(prims_of(po.get("action"))) == f["verb"]) if f["verb"] else None
        if pn and pn.get("design") is not None and pp in book.nodes and book.nodes[pp].get("design") is not None:
            ps = design_diff(sc, book.nodes[pp]["design"], pn["design"])["sign"]
            ov = set(ps) & set(f["_sign"])
            f["same_param"] = int(bool(ov))
            if ov:
                agree = sum(1 for k in ov if ps[k] == f["_sign"][k])
                f["reversed"] = int(agree * 2 < len(ov))
    f.pop("_sign", None)
    return f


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
    feas = [n["result"]["objective"] for n in nodes if n["result"].get("feasible") and n["result"].get("objective") is not None]
    if feas:
        return True, (min(feas) if direction == "min" else max(feas))
    return False, min(viol(n["result"], n_c) for n in nodes)


def s_p(problem, unit):
    for rd in [problem.get("reading0")] + [e.get("reading") for e in (problem.get("prior_evals") or [])]:
        fo = ((rd or {}).get("result") or {}).get("objective")
        if fo is not None and math.isfinite(fo) and fo != 0.0:
            return abs(float(fo))
    return float(unit)

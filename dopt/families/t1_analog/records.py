"""T1 on the W1 ingest records (spec_v1 §10): one DesignEnv per source
convention, all registered under family "T1" (AnalogEnv.load dispatches on
design0["format"]).

    format            convention              bench (solver of record)
    spectre_params    PTM-Spectre-syntax      SLIC's released evaluator path (slic_worker.py, SLIC env)
    loadbench_params  SKY130-ngspice          LOADBench CombinedTestBench.cir + standalone_tb_extract.py,
                                              LOADBench reduced_sky130_combined, ngspice 44.2
    spice_params      SKY130-ngspice          AnalogGym TB_*_ACDC / TB_*_Tran, sky130 tt, ngspice 44.2
    netlist_json      SKY130-ngspice          the row's own testbench (pphilip/analog-circuits-sky130), ngspice 44.2

The design is {"params": {name: value}} with values in the verb units
(um, uA, V, pF, kohm, counts); each backend converts to its netlist's units.
Verbs are the T1 set: SET_W / SET_L / SET_M (device), SET_BIAS (source),
SET_CC (capacitor), SET_RZ (resistor), MATCH(devA, devB).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...env import ArgSpec, Edit, Result, VectorSpace, VerbSpec
from ..common import FamilyEnv, constraint, num
from .topology import si

_f = num
COUNT_KINDS = ("M", "CN", "RN")
SCALE = {"W": 1e-6, "L": 1e-6, "I": 1e-6, "C": 1e-12, "R": 1e3, "V": 1.0, "M": 1.0, "CN": 1.0, "RN": 1.0}
UNIT = {"W": "um", "L": "um", "I": "uA", "C": "pF", "R": "kohm", "V": "V", "M": "", "CN": "MIM units",
        "RN": "poly units"}
VERB_OF = {"W": "SET_W", "L": "SET_L", "M": "SET_M", "I": "SET_BIAS", "V": "SET_BIAS", "C": "SET_CC", "R": "SET_RZ",
           "CN": "SET_CC", "RN": "SET_RZ"}


def to_verb(kind: str, v_si: float):
    if kind in COUNT_KINDS:
        return int(round(v_si))
    return float("%.10g" % (v_si / SCALE[kind]))


def to_si(kind: str, v) -> float:
    if kind in COUNT_KINDS:
        return int(v)
    return float(v) * SCALE[kind]


class ParamBenchEnv(FamilyEnv):
    """Shared grammar / apply / helpers over a parameter table.

    Subclasses fill in load():
        self.kinds   {param: kind}           kind in W L M I V C R
        self.owner   {param: element name}
        self.dtype   {device: "nfet" | "pfet"}
        self.bounds  {kind: (lo, hi)}
    and implement _metrics(design) -> (values {metric: float|None}, native dict, failure|None).
    """
    family = "T1"
    BOUNDS = {"W": (0.1, 1000.0), "L": (0.03, 100.0), "M": (1, 1000), "I": (0.001, 10000.0),
              "V": (0.0, 3.3), "C": (0.0001, 1000.0), "R": (0.0001, 100000.0), "CN": (1, 2000), "RN": (1, 500)}

    def load(self, problem: dict) -> None:
        super().load(problem)
        self.kinds: Dict[str, str] = {}
        self.owner: Dict[str, str] = {}
        self.dtype: Dict[str, str] = {}
        self.bounds = dict(self.BOUNDS)
        self.cons_spec = self._normalise_constraints(problem.get("constraints") or [])

    @staticmethod
    def source_design(problem: dict) -> dict:
        """The record's design in its source format (kept in spec once filled)."""
        sp = problem.get("spec") or {}
        return sp.get("source_design0") or problem["design0"]

    @staticmethod
    def source_solver(problem: dict) -> dict:
        sp = problem.get("spec") or {}
        return sp.get("source_solver") or problem.get("solver") or {}

    # -- constraints ---------------------------------------------------------
    @staticmethod
    def _normalise_constraints(cons: List[dict]) -> List[dict]:
        """Unique names; '== true' rule sets become 'fraction satisfied >= 1'."""
        out, seen = [], {}
        names = {c.get("name") for c in cons}
        for c in cons:
            c = dict(c)
            if c.get("limit") is None:
                continue                       # unset (filled from the pool by the record filler)
            if c.get("op") == "==":
                c = {"name": c["name"] + "_satisfied_fraction", "op": ">=", "limit": 1.0, "units": "",
                     "metric": c["name"]}
            elif not c.get("metric"):
                # a filled record keeps "metric"; one written without it is read back by name
                n0 = c["name"]
                if n0.endswith("_satisfied_fraction"):
                    c["metric"] = n0[: -len("_satisfied_fraction")]
                elif n0.endswith(("_max", "_min")) and n0[:-4] in names:
                    c["metric"] = n0[:-4]
                else:
                    c["metric"] = n0
            n = c["name"]
            if n in seen:
                c["name"] = n + ("_max" if c["op"] == "<=" else "_min")
            seen[n] = 1
            out.append(c)
        return out

    # -- table helpers ---------------------------------------------------------
    def devices(self) -> List[str]:
        return sorted({self.owner[p] for p, k in self.kinds.items() if k in ("W", "L", "M")})

    def elements(self, kinds: Tuple[str, ...]) -> List[str]:
        return sorted({self.owner[p] for p, k in self.kinds.items() if k in kinds})

    def param_of(self, element: str, kind: str) -> Optional[str]:
        for p, k in self.kinds.items():
            if self.owner[p] == element and k == kind:
                return p
        return None

    # -- grammar ---------------------------------------------------------------
    def grammar(self) -> List[VerbSpec]:
        devs = tuple(self.devices())
        out = []
        if devs:
            dv = ArgSpec("device", "enum", choices=devs)
            for k, name, doc in (("W", "SET_W", "set the gate width of the device"),
                                 ("L", "SET_L", "set the gate length of the device"),
                                 ("M", "SET_M", "set the multiplier (parallel devices) of the device")):
                if any(v == k for v in self.kinds.values()):
                    lo, hi = self.bounds[k]
                    out.append(VerbSpec(name, (dv, ArgSpec(k.lower(), "int" if k == "M" else "float",
                                                           UNIT[k], lo, hi)), doc))
        for verb, kinds, doc in (("SET_BIAS", ("I", "V"), "set a bias current (uA) or bias voltage (V)"),
                                 ("SET_CC", ("C", "CN"), "set a capacitor (pF, or a count of MIM units)"),
                                 ("SET_RZ", ("R", "RN"), "set a resistor (kohm, or a parallel count of poly units)")):
            els = self.elements(kinds)
            if els:
                # each element's own range: on the ArgSpec when all share one, else in the doc only
                kind_of = {self.owner[p]: k for p, k in self.kinds.items() if k in kinds}
                rng = {e: tuple(self.bounds[kind_of[e]]) for e in els}
                units = sorted({UNIT[kind_of[e]] for e in els})
                if len(set(rng.values())) == 1:
                    lo, hi = rng[els[0]]
                    arg = ArgSpec("value", "float", "/".join(units), float(lo), float(hi))
                else:
                    arg = ArgSpec("value", "float", "/".join(units), None, None,
                                  doc="; ".join("%s in %s, %g..%g" % (e, UNIT[kind_of[e]], rng[e][0], rng[e][1])
                                                for e in els))
                out.append(VerbSpec(verb, (ArgSpec("element", "enum", choices=tuple(els)), arg), doc))
        if len(devs) > 1:
            out.append(VerbSpec("MATCH", (ArgSpec("devA", "enum", choices=devs),
                                          ArgSpec("devB", "enum", choices=devs)),
                                "give devB the W, L and m of devA (same transistor type)"))
        return out

    def apply_edit(self, d: dict, e: Edit) -> Tuple[Optional[dict], Optional[str]]:
        P, v, a = d["params"], e.verb, e.args
        if v in ("SET_W", "SET_L", "SET_M"):
            k = v[-1]
            p = self.param_of(a[0], k)
            if p is None:
                return None, "%s has no independent %s (tied by the topology)" % (a[0], k)
            P[p] = int(a[1]) if k == "M" else float(a[1])
            return d, None
        if v in ("SET_BIAS", "SET_CC", "SET_RZ"):
            kinds = {"SET_BIAS": ("I", "V"), "SET_CC": ("C", "CN"), "SET_RZ": ("R", "RN")}[v]
            p = next((q for q in self.kinds if self.owner[q] == a[0] and self.kinds[q] in kinds), None)
            if p is None:
                return None, "no %s element %s" % (v, a[0])
            k = self.kinds[p]
            lo, hi = self.bounds[k]
            val = float(a[1])
            if not (lo <= val <= hi):
                return None, "%s %s: %g %s outside %g..%g" % (v, a[0], val, UNIT[k], lo, hi)
            if k in COUNT_KINDS:
                if val != int(val):
                    return None, "%s %s: the %s count must be an integer" % (v, a[0], UNIT[k])
                val = int(val)
            P[p] = val
            return d, None
        if v == "MATCH":
            if a[0] == a[1]:
                return None, "devA and devB are the same device"
            ta, tb = self.dtype.get(a[0]), self.dtype.get(a[1])
            if ta and tb and ta != tb:
                return None, "%s is %s, %s is %s" % (a[0], ta, a[1], tb)
            for k in ("W", "L", "M"):
                pa, pb = self.param_of(a[0], k), self.param_of(a[1], k)
                if pa and pb:
                    P[pb] = P[pa]
            return d, None
        return None, "unknown verb %s" % v

    # -- solve -----------------------------------------------------------------
    def _solve(self, d: dict) -> Result:
        vals, native, failure = self._metrics(d)
        ob = self.problem.get("objective", {})
        objective = vals.get(ob.get("name"))
        cons = [constraint(c["name"], c["op"], vals.get(c["metric"]), c["limit"], c.get("units") or "")
                for c in self.cons_spec]
        native = dict(native)
        native["values"] = vals
        if failure:
            return Result(objective, cons, False, {"native": native}, failure, 0.0)
        feas = objective is not None and all(c.satisfied for c in cons)
        return Result(objective, cons, feas, {"native": native}, None, 0.0)

    def rescore(self, res: Result) -> Result:
        """Constraints of an existing reading under this problem's spec (no call)."""
        if res.failure:
            return Result(res.objective, [constraint(c["name"], c["op"], None, c["limit"], c.get("units") or "")
                                          for c in self.cons_spec], False, res.diagnostics, res.failure, 0.0)
        vals = (res.diagnostics.get("native") or {}).get("values", {})
        ob = self.problem.get("objective", {})
        objective = vals.get(ob.get("name"))
        cons = [constraint(c["name"], c["op"], vals.get(c["metric"]), c["limit"], c.get("units") or "")
                for c in self.cons_spec]
        return Result(objective, cons, objective is not None and all(c.satisfied for c in cons),
                      res.diagnostics, None, res.solver_seconds)

    def _metrics(self, d: dict):
        raise NotImplementedError

    # -- printouts -------------------------------------------------------------
    def _bench_line(self) -> str:
        return "SIMULATION"

    def render(self, res: Result) -> str:
        n = res.diagnostics.get("native") or {}
        out = [self._bench_line()]
        if n.get("op"):
            out.append("OPERATING POINT")
            out.append("device       type   id[uA]    vgs[V]   vds[V]   vth[V]   vdsat[V] gm[uS]    gds[uS]   region")
            for row in n["op"]:
                out.append("%-12s %-6s %-9s %-8s %-8s %-8s %-8s %-9s %-9s %s" % tuple(
                    [row[0], row[1]] + [_f(x) for x in row[2:9]] + [row[9] or "-"]))
        vals = n.get("values") or {}
        if vals:
            out.append("MEASUREMENTS: " + "; ".join("%s %s" % (k, _f(v)) for k, v in sorted(vals.items())))
        for line in n.get("extra_lines", []):
            out.append(line)
        if res.failure:
            out.append("SIMULATION FAILED: %s" % res.failure)
        ob = self.problem.get("objective", {})
        out.append("OBJECTIVE %s = %s %s (%simise)" % (ob.get("name"), _f(res.objective), ob.get("units", ""),
                                                      ob.get("direction", "min")))
        for c in res.constraints:
            out.append("%-28s %s %s : %s %s (margin %+.4f)" % (c.name, c.op, _f(c.limit), _f(c.value),
                                                               "ok" if c.satisfied else "VIOLATED", c.margin))
        out.append("FEASIBLE: %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def describe(self, d: dict) -> str:
        P = d["params"]
        out = ["DESIGN (W, L in um; bias in uA or V; C in pF; R in kohm)"]
        for dev in self.devices():
            parts = []
            for k in ("W", "L", "M"):
                p = self.param_of(dev, k)
                if p is not None:
                    parts.append("%s %s" % (k, ("%d" % P[p]) if k == "M" else ("%.6g" % P[p])))
            out.append("%-14s %-5s %s" % (dev, self.dtype.get(dev, ""), " ".join(parts)))
        rest = ["%s %.6g %s" % (self.owner[p], P[p], UNIT[k]) for p, k in sorted(self.kinds.items())
                if k not in ("W", "L", "M")]
        if rest:
            out.append("; ".join(rest))
        return "\n".join(out)

    # -- comparator helpers ------------------------------------------------------
    def legal_edits(self, d: dict, rng=None) -> List[Edit]:
        P, out = d["params"], []
        for p, k in sorted(self.kinds.items()):
            el, verb = self.owner[p], VERB_OF[k]
            lo, hi = self.bounds[k]
            if k in COUNT_KINDS:
                cands = [P[p] - max(1, int(0.2 * P[p])), P[p] + max(1, int(0.25 * P[p]))]
            elif k == "V":
                cands = [round(P[p] - 0.02, 4), round(P[p] + 0.02, 4)]
            else:
                cands = [float("%.4g" % (P[p] * 0.8)), float("%.4g" % (P[p] * 1.25))]
            for c in cands:
                if lo <= c <= hi and c != P[p]:
                    out.append(Edit(verb, (el, int(c) if k in COUNT_KINDS else c)))
        # ordered MATCH pairs of distinct same-type devices that change the design
        devs = self.devices()
        k0 = self.key(d)
        for a in devs:
            for b in devs:
                if a == b:
                    continue
                e = Edit("MATCH", (a, b))
                nd = self.apply(d, e)[0]
                if nd is not None and self.key(nd) != k0:
                    out.append(e)
        return out

    def vector_space(self, d: dict) -> VectorSpace:
        names = sorted(self.kinds)
        lo = [float(self.bounds[self.kinds[p]][0]) for p in names]
        hi = [float(self.bounds[self.kinds[p]][1]) for p in names]
        kinds = ["int" if self.kinds[p] in COUNT_KINDS else "cont" for p in names]
        log = [self.kinds[p] not in ("V",) and lo[i] > 0 for i, p in enumerate(names)]
        return VectorSpace(names, lo, hi, kinds, log)

    def to_vector(self, d: dict) -> List[float]:
        return [float(d["params"][p]) for p in sorted(self.kinds)]

    def from_vector(self, x: Sequence[float], template: dict) -> dict:
        d = copy.deepcopy(template)
        for p, v in zip(sorted(self.kinds), x):
            k = self.kinds[p]
            lo, hi = self.bounds[k]
            v = min(max(float(v), lo), hi)
            d["params"][p] = int(round(v)) if k in COUNT_KINDS else float("%.6g" % v)
        return d


# ════════════════════════════════════════════════════════════════════════════
# SLIC convention (PTM cards, Spectre syntax), solved by SLIC's evaluator path
# ════════════════════════════════════════════════════════════════════════════

SLIC_ENV_BIN = os.environ.get("DOPT_SLIC_BIN", "/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/slic/bin")
SLIC_REPO = os.environ.get("SLIC_REPO", "/trace/scratch/biosimmlab/wxu2/dopt_bench/repo/slic-agent")
SLIC_REV = "slic-agent@6f26623 (slic-data@55645752), PTM 65 nm bulk, ngspice-41 (SLIC env)"
_SLIC_SUFFIX = {"W": "u", "L": "u", "I": "u", "C": "p", "R": "k", "V": "", "M": ""}


class SlicWorker:
    """One persistent slic_worker.py process (SLIC's Python env), shared per process."""
    _inst = None
    _lock = threading.Lock()

    def __init__(self):
        env = dict(os.environ)
        env["PATH"] = SLIC_ENV_BIN + ":" + env.get("PATH", "")
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["SLIC_REPO"] = SLIC_REPO
        env.setdefault("SLIC_SCRATCH", os.environ.get("TMPDIR", "/tmp"))
        here = os.path.dirname(os.path.abspath(__file__))
        self.p = subprocess.Popen([os.path.join(SLIC_ENV_BIN, "python"), "-u", os.path.join(here, "slic_worker.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, env=env, bufsize=1)
        self.n = 0

    @classmethod
    def get(cls) -> "SlicWorker":
        with cls._lock:
            if cls._inst is None or cls._inst.p.poll() is not None:
                cls._inst = SlicWorker()
            return cls._inst

    def call(self, req: dict) -> dict:
        with self._lock:
            self.n += 1
            req = dict(req, id=self.n)
            self.p.stdin.write(json.dumps(req) + "\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("SLIC worker exited")
        return json.loads(line)


class SlicEnv(ParamBenchEnv):
    BOUNDS = {"W": (0.065, 500.0), "L": (0.065, 50.0), "M": (1, 1000), "I": (0.001, 5000.0),
              "V": (0.0, 1.2), "C": (0.0001, 1000.0), "R": (0.001, 100000.0)}

    def load(self, problem: dict) -> None:
        super().load(problem)
        d0 = self.source_design(problem)
        self.topology = d0["topology"]
        self.netlist = d0["netlist"]
        self.fixed = {}
        self.src_params = d0.get("src_params") or d0["params"]
        for dev, plist in (d0.get("tunable") or {}).items():
            short = dev.split(".")[-1]
            letter = short[0].upper()
            for p in plist:
                pl = p.lower()
                if letter == "M":
                    k = "W" if pl.endswith("_w") else "L" if pl.endswith("_l") else "M" if pl.endswith(("_m", "_nf")) else None
                elif letter == "R":
                    k = "R"
                elif letter == "C":
                    k = "C"
                elif letter == "I":
                    k = "I"
                elif letter == "V":
                    k = "V"
                else:
                    k = None
                if k:
                    self.kinds[p], self.owner[p] = k, dev
            if letter == "M":
                m = re.search(r"%s\s*\([^)]*\)\s*(\w+)" % re.escape(short), self.netlist)
                if m:
                    self.dtype[dev] = "pfet" if m.group(1).lower().startswith("p") else "nfet"
        for p, v in d0["params"].items():
            if p not in self.kinds:
                self.fixed[p] = v
        self.tech_node = (problem.get("meta") or {}).get("tech_node") or "65nm"
        self.solver = {"name": "slic-evaluator", "version": SLIC_REV,
                       "settings": {"tech_node": self.tech_node, "convention": "PTM-Spectre-syntax",
                                    "testbench": "SLIC netlist_gen testbench (construct_netlist_from_dataset)"}}

    def design0_params(self) -> dict:
        d0 = self.source_design(self.problem)
        return {"params": {p: to_verb(k, si(str(d0["params"][p]))) for p, k in self.kinds.items()}}

    def _bench_line(self) -> str:
        return "SLIC EVALUATOR (ngspice, PTM %s card, Spectre-syntax netlist)  topology %s" % (
            self.tech_node, self.topology)

    def _metrics(self, d: dict):
        params = {p: str(v) for p, v in self.fixed.items()}
        for p, v in d["params"].items():
            k = self.kinds[p]
            params[p] = ("%d" % v) if k == "M" else (repr(float(v)) + _SLIC_SUFFIX[k])
        out = SlicWorker.get().call({"topology": self.topology, "netlist": self.netlist, "params": params,
                                     "tech_node": self.tech_node})
        if not out.get("ok"):
            return {}, {}, "SLIC evaluator error: %s" % out.get("error")
        m = out["metrics"]
        vals = {"gain_dB": m.get("gain_dB"), "power_uW": m.get("power_uW"),
                "bandwidth_MHz": m.get("bandwidth_MHz"), "phase_margin_deg": m.get("phase_margin_deg")}
        lines = ["bandwidth kind %s; in-band flatness %s dB; phase margin status %s; offset %s V; CMRR %s dB; "
                 "PSRR+ %s dB; PSRR- %s dB" % (m.get("bandwidth_kind"), _f(m.get("inband_flatness_db")),
                                               m.get("phase_margin_status"), _f(m.get("offset_v")),
                                               _f(m.get("cmrr_db")), _f(m.get("psrr_plus_db")),
                                               _f(m.get("psrr_minus_db")))]
        native = {"extra_lines": lines, "slic_seconds": out.get("seconds"), "op": _slic_op(out.get("op_data"))}
        if not m.get("valid", True):
            lines.append("SLIC evaluator: %s (%s)" % (m.get("error_type") or "not valid",
                                                     str(m.get("feedback") or "")[:200]))
            if vals["gain_dB"] is None and vals["power_uW"] is None:
                return vals, native, "SLIC simulation not valid: %s" % (m.get("error_type") or m.get("feedback"))
        return vals, native, None


def _slic_op(op) -> list:
    rows = []
    if not isinstance(op, dict):
        return rows
    for dev, q in sorted(op.items()):
        if not isinstance(q, dict) or "id" not in q:
            continue
        vgs, vds, vth, vds_ = q.get("vgs"), q.get("vds"), q.get("vth"), q.get("vdsat")
        reg = q.get("region")
        rows.append([dev, q.get("type", ""), None if q.get("id") is None else q["id"] * 1e6, vgs, vds, vth, vds_,
                     None if q.get("gm") is None else q["gm"] * 1e6,
                     None if q.get("gds") is None else q["gds"] * 1e6, reg])
    return rows


# ════════════════════════════════════════════════════════════════════════════
# LOADBench (SKY130-ngspice, LOADBench's reduced PDK and extractor)
# ════════════════════════════════════════════════════════════════════════════

LOADBENCH_TB = os.environ.get("DOPT_LOADBENCH_TB", "/trace/scratch/biosimmlab/wxu2/dopt/data/loadbench_tb")
_STAGE_DIR = {"OneStageOpAmps.zip": "OneStageOpAmps", "TwoStageOpAmps.zip": "TwoStageOpAmps",
              "ThreeStageOpAmps.zip": "ThreeStageOpAmps", "SymmetricalOpAmps.zip": "SymmetricalOpAmps"}


class LoadbenchEnv(ParamBenchEnv):
    BOUNDS = {"W": (0.42, 1000.0), "L": (0.15, 30.0), "M": (1, 100), "I": (0.01, 1000.0),
              "V": (0.0, 1.8), "C": (0.01, 100.0), "R": (0.01, 10000.0)}

    def load(self, problem: dict) -> None:
        super().load(problem)
        meta = problem.get("meta") or {}
        self.topology = meta["topology"]
        self.run_dir = os.path.join(LOADBENCH_TB, _STAGE_DIR[meta["stages_zip"]], self.topology, "example_run")
        tb = open(os.path.join(self.run_dir, "CombinedTestBench.cir")).read()
        self.params_template = open(os.path.join(self.run_dir, "params.cir")).read()
        independent = set()
        for line in self.params_template.splitlines():
            mm = re.match(r"\s*\.param\s+(\w+)\s*=\s*(\S+)", line)
            if mm:
                if mm.group(2).lower() == "error":
                    independent.add(mm.group(1))   # LOADBench's placeholder for a free parameter
                    continue
                try:
                    si(mm.group(2))
                    independent.add(mm.group(1))
                except ValueError:
                    pass                      # tied to another parameter by the topology
        for p in self.source_design(problem)["params"]:
            if p not in independent:
                continue
            m = re.match(r"param_([lwm])(.+)$", p)
            if m and not p.startswith("param_c"):
                k = {"l": "L", "w": "W", "m": "M"}[m.group(1)]
                self.kinds[p], self.owner[p] = k, m.group(2)
            elif p.startswith("param_c"):
                self.kinds[p], self.owner[p] = "C", p[len("param_"):]
        for dev in set(self.owner.values()):
            m = re.search(r"param_[lw]%s\b[^\n]*" % re.escape(dev), tb)
            line = m.group(0) if m else ""
            mm = re.search(r"^\s*x\S*\s.*?(sky130_fd_pr__([np])fet\w*)[^\n]*param_[lw]%s\b" % re.escape(dev),
                           tb, flags=re.IGNORECASE | re.MULTILINE)
            if mm:
                self.dtype[dev] = "pfet" if mm.group(2).lower() == "p" else "nfet"
            elif "pmos" in dev.lower():
                self.dtype[dev] = "pfet"
            elif "nmos" in dev.lower():
                self.dtype[dev] = "nfet"
        self.cond = self.source_solver(problem).get("settings", {}).get("conditions", {})
        self.solver = {"name": "ngspice", "version": "44.2",
                       "settings": {"pdk": "LOADBench reduced_sky130_combined (Zenodo 21759759), tt; "
                                           "params.cir W/L in um",
                                    "testbench": "%s/example_run/CombinedTestBench.cir" % self.topology,
                                    "extractor": "standalone_tb_extract.py", "convention": "SKY130-ngspice",
                                    "conditions": self.cond}}

    def design0_params(self) -> dict:
        P = self.source_design(self.problem)["params"]
        out = {}
        for p, k in self.kinds.items():
            v = float(P[p])
            out[p] = int(round(v)) if k == "M" else (float("%.10g" % (v * 1e12)) if k == "C" else v)
        return {"params": out}

    def witness_params(self, w: dict) -> dict:
        out = {}
        P0 = self.source_design(self.problem)["params"]
        for p, k in self.kinds.items():
            v = float(w.get(p, P0[p]))
            out[p] = int(round(v)) if k == "M" else (float("%.10g" % (v * 1e12)) if k == "C" else v)
        return {"params": out}

    def _bench_line(self) -> str:
        c = self.cond
        return ("NGSPICE 44.2  LOADBench combined testbench  %s  sky130 tt  vdd %s V  Cload %s F  "
                "ibias %s" % (self.topology, c.get("vdd"), c.get("Cload"), c.get("ibias")))

    def _params_cir(self, d: dict) -> str:
        P = d["params"]
        lines = []
        for line in self.params_template.splitlines():
            m = re.match(r"\s*\.param\s+(\w+)\s*=\s*(\S+)", line)
            if m and m.group(1) in P:
                k = self.kinds[m.group(1)]
                v = P[m.group(1)]
                # LOADBench's params.cir convention: W/L in um (the sky130 cells run at
                # scale 1e-6), capacitors in F
                val = ("%d" % v) if k == "M" else (repr(float(v)) if k in ("W", "L") else repr(float(v) * 1e-12))
                lines.append(".param %s=%s" % (m.group(1), val))
            else:
                lines.append(line)
        return "\n".join(lines) + "\n"

    def _metrics(self, d: dict):
        from .env import ngspice_path
        tmp = tempfile.mkdtemp(prefix="lb_")
        try:
            run = os.path.join(tmp, "a", "b")
            os.makedirs(run)
            for f in (".spiceinit", "standalone_tb_extract.py"):
                shutil.copy(os.path.join(self.run_dir, f), os.path.join(run, f))
            with open(os.path.join(run, ".spiceinit"), "a") as fh:
                fh.write("\nset num_threads=1\n")     # one core per call (LOADBench leaves it unset)
            tb = open(os.path.join(self.run_dir, "CombinedTestBench.cir")).read()
            # LOADBench's own continuous-model library (its sizes reach W ~ 1 mm at nf = 1,
            # outside the binned sky130 cards); the relative path is made absolute
            lib = os.path.join(LOADBENCH_TB, "reduced_sky130_combined", "sky130.lib.spice")
            tb = re.sub(r"^(\s*\.lib\s+)\S*reduced_sky130_combined/sky130\.lib\.spice(\s+tt\s*)$",
                        lambda m: m.group(1) + lib + m.group(2), tb, flags=re.MULTILINE | re.IGNORECASE)
            with open(os.path.join(run, "CombinedTestBench.cir"), "w") as fh:
                fh.write(tb)
            with open(os.path.join(run, "params.cir"), "w") as fh:
                fh.write(self._params_cir(d))
            ng = subprocess.run([ngspice_path(), "-b", "CombinedTestBench.cir"], cwd=run, capture_output=True,
                                text=True, timeout=300)
            ex = subprocess.run([os.environ.get("DOPT_PYTHON", "python"), "standalone_tb_extract.py", "."], cwd=run,
                                capture_output=True, text=True, timeout=120)
            if os.environ.get("DOPT_DEBUG_LB"):
                print("NG", ng.returncode, ng.stdout[-1500:], ng.stderr[-1500:], "EX", ex.stdout[-500:], ex.stderr[-800:],
                      os.listdir(run))
            path = os.path.join(run, "TB.extract")
            if not os.path.exists(path):
                return {}, {}, "LOADBench extractor produced no TB.extract"
            perf, rules = {}, {}
            sec = None
            for line in open(path):
                s = line.strip()
                if s.startswith("Begin "):
                    sec = s.split()[1]
                    continue
                if s.startswith("End ") or "=" not in s:
                    continue
                k, v = [x.strip() for x in s.split("=", 1)]
                try:
                    fv = float(v)
                except ValueError:
                    continue
                (perf if sec == "Performances" else rules)[k] = fv
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        def ok(x):
            return x is not None and math.isfinite(x) and abs(x) < 1e12

        n_ok = sum(1 for v in rules.values() if ok(v) and v >= 0)
        vals = {"power_W": perf.get("P") if ok(perf.get("P")) else None,
                "dc_gain_dB": perf.get("dc_gain") if ok(perf.get("dc_gain")) else None,
                "ft_Hz": perf.get("ft") if ok(perf.get("ft")) else None,
                "phase_margin_deg": perf.get("phaseMargin") if ok(perf.get("phaseMargin")) else None,
                "sizing_rules": (n_ok / len(rules)) if rules else None}
        failing = sorted((k for k, v in rules.items() if not (ok(v) and v >= 0)))
        lines = ["LOADBench performances: " + "; ".join("%s %s" % (k, _f(v)) for k, v in perf.items()),
                 "sizing rules satisfied %d of %d%s" % (n_ok, len(rules), (": failing " + ", ".join(failing[:20]) +
                                                                          (" ..." if len(failing) > 20 else ""))
                                                       if failing else "")]
        native = {"extra_lines": lines, "perf": perf}
        if vals["power_W"] is None and vals["dc_gain_dB"] is None:
            return vals, native, "no operating point / analysis results"
        return vals, native, None


ENV_BY_FORMAT = {"spectre_params": SlicEnv, "loadbench_params": LoadbenchEnv}


# ════════════════════════════════════════════════════════════════════════════
# AnalogGym amplifiers on AnalogGym's own benches (TB_Amplifier_ACDC + TB_Amplifier_Tran)
# ════════════════════════════════════════════════════════════════════════════

def _settle(t, v, v_final, t0, t1, d0=0.01):
    """AnalogGym perf_extraction_amp: first time after which |v - v_final| / v_final stays below d0."""
    import numpy as np
    idx = (t >= t0) & (t <= t1)
    tt, vv = t[idx], v[idx]
    if tt.size < 3:
        return None, None
    delta = np.abs((vv - v_final) / v_final)
    bad = np.flatnonzero(delta >= d0)
    settle = (tt[bad[-1] + 1] - t0) if bad.size and bad[-1] + 1 < tt.size else (0.0 if not bad.size else None)
    mid = 0.5 * (vv[0] + v_final)
    cross = np.flatnonzero((vv - mid) * np.sign(v_final - vv[0]) >= 0)
    sr = None
    if cross.size:
        g = np.gradient(vv, tt)
        sr = float(abs(g[cross[0]])) / 1e6            # V/us
    return sr, (None if settle is None else float(settle))


class AnalogGymAmpEnv(ParamBenchEnv):
    BOUNDS = {"W": (0.42, 100.0), "L": (0.15, 20.0), "M": (1, 2000), "I": (0.05, 500.0),
              "V": (0.0, 1.8), "C": (0.01, 100.0), "R": (0.01, 10000.0)}
    T_SWEEP = (-40.0, 125.0, 5.0)

    def load(self, problem: dict) -> None:
        super().load(problem)
        src = self.source_design(problem)
        self.netlist = src["netlist"]
        self.circuit = src.get("circuit")
        m = re.search(r"^\.subckt\s+(\S+)", self.netlist, flags=re.IGNORECASE | re.MULTILINE)
        self.subckt = m.group(1)
        self.fixed = {}
        for p, v in src["params"].items():
            mm = re.match(r"MOSFET_\d+_\d+_([LWM])_(\w+?)_([NP])MOS$", p)
            if mm:
                dev = "%s_%s" % (mm.group(2), mm.group(3))
                self.kinds[p], self.owner[p] = mm.group(1), dev
                self.dtype[dev] = "pfet" if mm.group(3) == "P" else "nfet"
                continue
            for pat, k, fmt in ((r"CAPACITOR_(\d+)$", "C", "C%s"), (r"CURRENT_(\d+)_BIAS$", "I", "I%s"),
                                (r"RESISTOR_(\d+)$", "R", "R%s")):
                mm = re.match(pat, p)
                if mm and re.search(r"\b%s\b" % p, self.netlist):
                    self.kinds[p], self.owner[p] = k, fmt % mm.group(1)
                    break
            else:
                self.fixed[p] = v
        st = self.source_solver(problem).get("settings", {})
        self.vdd = float(st.get("vdd", 1.8))
        # cload_pF comes from AnalogGym's RL circuit class; circuits without one keep the
        # testbench's own PARAM_CLOAD (500 pF in TB_Amplifier_ACDC/Tran)
        cl = st.get("cload_pF")
        self.cload = float(500 if cl is None else cl) * 1e-12
        self.vcm = self.vdd * 0.25
        self.solver = {"name": "ngspice", "version": "44.2",
                       "settings": {"pdk": "sky130A volare c6d73a35 tt (dopt_tt.lib.spice)",
                                    "testbench": "AnalogGym TB_Amplifier_ACDC + TB_Amplifier_Tran (dopt port: one run, "
                                                 "temperature sweep in 5 C steps)",
                                    "vdd": self.vdd, "cload_pF": self.cload * 1e12, "vcm": self.vcm,
                                    "convention": "SKY130-ngspice"}}

    def design0_params(self) -> dict:
        P = self.source_design(self.problem)["params"]
        return {"params": {p: to_verb(k, si(str(P[p]))) for p, k in self.kinds.items()}}

    def _bench_line(self) -> str:
        return ("NGSPICE 44.2  SkyWater sky130 tt  AnalogGym amplifier benches (ACDC + Tran)  %s  VDD %g V  "
                "VCM %g V  CL %s pF" % (self.circuit, self.vdd, self.vcm, _f(self.cload * 1e12)))

    def _netlist(self, d: dict) -> str:
        from .env import pdk_root
        lib = os.path.join(pdk_root(), "sky130A", "libs.tech", "ngspice", "dopt_tt.lib.spice")
        params = [".param %s=%s" % (p, repr(to_si(k, d["params"][p]))) for p, k in sorted(self.kinds.items())]
        params += [".param %s=%s" % (p, v) for p, v in sorted(self.fixed.items())]
        sub = self.subckt
        t0, t1, ts = self.T_SWEEP
        return "\n".join([
            "* dopt AnalogGym amplifier bench", '.include "%s"' % lib, self.netlist] + params + [
            ".param supply_voltage=%g VCM=%g PARAM_CLOAD=%g" % (self.vdd, self.vcm, self.cload),
            ".param GBW_ideal=5e4 STEP_TIME='10/GBW_ideal'",
            "V1 vdd 0 'supply_voltage'", "V2 vss 0 0", "Vindc opin 0 'VCM'", "Vin signal_in 0 dc 'VCM' ac 1",
            "Lfb opout opout_dc 1T", "Cin opout_dc signal_in 1T",
            "Xop1 vss vdd opout_dc opin opout %s" % sub, "Cload1 opout 0 'PARAM_CLOAD'",
            "xop2 vss vdd cm2 cm1 cm3 %s" % sub, "Cload2 cm3 0 'PARAM_CLOAD'", "vcmdc cm0 0 'VCM'",
            "vcmac1 cm1 cm0 0 ac=1", "vcmac2 cm2 cm3 0 ac=1",
            "VGNDApsrr gndpsrr 0 0 AC=1", "VVDDApsrr vddpsrr 0 'supply_voltage' AC=1",
            "xop3 vss vddpsrr ppsr1 opin ppsr1 %s" % sub, "Cload3 ppsr1 0 'PARAM_CLOAD'",
            "xop4 gndpsrr vdd npsr1 opin npsr1 %s" % sub, "Cload4 npsr1 0 'PARAM_CLOAD'",
            "VVDDdc vdddc 0 'supply_voltage'", "xop5 vss vdddc vout6 opin vout6 %s" % sub,
            "Cload5 vout6 0 'PARAM_CLOAD'",
            "VVISR visr 0 pulse(0.3 0.5 1u 1p 1p 'STEP_TIME' 1)", "xop6 vss vdd vout3 visr vout3 %s" % sub,
            "CLoad6 vout3 0 'PARAM_CLOAD'",
            ".control", "set wr_singlescale", "option numdgt=7",
            "dc temp %g %g %g" % (t0, t1, ts), "wrdata dct.txt v(vout6) i(vvdddc)",
            "ac dec 20 1e-4 1e9", "wrdata ac.txt vdb(opout) vp(opout) vdb(cm3) vdb(ppsr1) vdb(npsr1)",
            "tran 1u 401u", "wrdata tran.txt v(visr) v(vout3)",
            "quit", ".endc", ".end"])

    def _metrics(self, d: dict):
        import numpy as np
        from .env import _read_wrdata, ngspice_path, ugf_pm
        tmp = tempfile.mkdtemp(prefix="ag_")
        try:
            with open(os.path.join(tmp, ".spiceinit"), "w") as fh:
                fh.write("set ngbehavior=hsa\nset ng_nomodcheck\nset skywaterpdk\nset num_threads=1\n")
            with open(os.path.join(tmp, "tb.cir"), "w") as fh:
                fh.write(self._netlist(d))
            p = subprocess.run([ngspice_path(), "-b", "tb.cir"], cwd=tmp, capture_output=True, text=True, timeout=600)
            dct, ac, tr = (_read_wrdata(os.path.join(tmp, n)) for n in ("dct.txt", "ac.txt", "tran.txt"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        vals = {k: None for k in ("dc_gain_dB", "gbw_Hz", "phase_margin_deg", "cmrr_dB", "psrr_pos_dB",
                                  "psrr_neg_dB", "temp_coeff", "offset_V", "power_mW", "power_W",
                                  "slew_rate_V_per_us", "settling_time_s")}
        if dct is None or ac is None:
            err = [l for l in (p.stdout + p.stderr).splitlines() if re.search(r"error|fail", l, re.I)]
            return vals, {}, "ngspice: no DC / AC result (%s)" % (err[0].strip() if err else "no output")
        T, vo, idd = dct[:, 0], dct[:, 1], dct[:, 2]
        i25 = int(np.argmin(np.abs(T - 25.0)))
        vals["power_mW"] = float(-idd[i25] * self.vdd * 1e3)
        vals["power_W"] = vals["power_mW"] / 1e3
        vals["offset_V"] = float(abs(vo[i25] - self.vcm))
        vals["temp_coeff"] = float((vo.max() - vo.min()) / abs(vo.mean()) / 165.0) if abs(vo.mean()) > 0 else None
        f, db, ph = ac[:, 0], ac[:, 1], np.degrees(ac[:, 2])
        ugf, pm = ugf_pm(f, db, ph)
        vals.update({"dc_gain_dB": float(db[0]), "gbw_Hz": ugf, "phase_margin_deg": pm,
                     "cmrr_dB": float(ac[0, 3]), "psrr_pos_dB": float(ac[0, 4]), "psrr_neg_dB": float(ac[0, 5])})
        lines = []
        if tr is not None:
            t, vin, vout = tr[:, 0], tr[:, 1], tr[:, 2]
            step = 10 / 5e4
            sr_p, ts_p = _settle(t, vout, 0.5, 1e-6, 1e-6 + step)
            sr_n, ts_n = _settle(t, vout, 0.3, 1e-6 + step, float(t[-1]))
            if sr_p is not None and sr_n is not None:
                vals["slew_rate_V_per_us"] = min(sr_p, sr_n)
            if ts_p is not None and ts_n is not None:
                vals["settling_time_s"] = max(ts_p, ts_n)
            lines.append("TRAN step 0.3->0.5 V: slew rise %s / fall %s V/us; settling (1%%) rise %s / fall %s s"
                         % (_f(sr_p), _f(sr_n), _f(ts_p), _f(ts_n)))
        lines.append("DC over temperature %g..%g C: vout %s..%s V" % (T[0], T[-1], _f(vo.min(), 6), _f(vo.max(), 6)))
        return vals, {"extra_lines": lines}, None


ENV_BY_FORMAT["spice_params"] = AnalogGymAmpEnv


# ════════════════════════════════════════════════════════════════════════════
# pphilip/analog-circuits-sky130 rows: the row's own testbench and device values
# ════════════════════════════════════════════════════════════════════════════

_DUT_RE = re.compile(r"^\*\s*---\s*DUT", re.IGNORECASE)


class Sky130RowEnv(ParamBenchEnv):
    """The row's testbench text, with two changes: the model library path, and the AC sources.
    The release drives VDD with AC 1 in the same AC analysis as the signal source, so its
    'gain' mixes signal gain and supply feed-through; here the gain/UGF/PM sweep has VDD AC 0
    and PSRR is a second sweep with the signal AC 0 and VDD AC 1."""
    BOUNDS = {"W": (0.42, 500.0), "L": (0.15, 20.0), "M": (1, 100), "I": (0.01, 5000.0),
              "V": (0.0, 1.8), "C": (0.001, 1000.0), "R": (0.001, 10000.0)}

    def load(self, problem: dict) -> None:
        super().load(problem)
        st = self.source_solver(problem).get("settings", {})
        self.tb = st["testbench_spice"]
        lines = self.tb.splitlines()
        self.dut = []                      # (line index, kind, element, tokens)
        in_dut = False
        for i, line in enumerate(lines):
            s = line.strip()
            if _DUT_RE.match(s):
                in_dut = True
                continue
            if in_dut and (s.startswith("* ---") or s.startswith(".control") or re.match(r"^CL\s", s)):
                in_dut = False
            if not in_dut or not s or s.startswith("*"):
                continue
            tok = s.split()
            c = tok[0][0].upper()
            if c == "X":
                el = tok[0][1:]
                kw = {t.split("=")[0].upper(): t.split("=")[1] for t in tok if "=" in t}
                model = next((t for t in tok if t.startswith("sky130_fd_pr__")), "")
                self.dtype[el] = "pfet" if "pfet" in model else "nfet"
                for k in ("W", "L"):
                    if k in kw:
                        self.kinds["%s.%s" % (el, k)], self.owner["%s.%s" % (el, k)] = k, el
                self.dut.append((i, "X", el, tok))
            elif c in ("R", "C") and len(tok) >= 4:
                try:
                    si(tok[3])
                except ValueError:
                    continue
                self.kinds["%s.%s" % (tok[0], c)], self.owner["%s.%s" % (tok[0], c)] = c, tok[0]
                self.dut.append((i, c, tok[0], tok))
            elif c == "I" and len(tok) >= 5 and tok[3].upper() == "DC":
                self.kinds["%s.I" % tok[0]], self.owner["%s.I" % tok[0]] = "I", tok[0]
                self.dut.append((i, "I", tok[0], tok))
        self.lines = lines
        self.out_node = "VOUT1"
        m = re.search(r"vdb\((\w+)\)", self.tb)
        if m:
            self.out_node = m.group(1)
        self.solver = {"name": "ngspice", "version": "44.2",
                       "settings": {"pdk": "sky130A volare c6d73a35 tt (dopt_tt.lib.spice)",
                                    "testbench": "row testbench_spice, VDD AC 0 for gain/UGF/PM, PSRR in a second "
                                                 "AC sweep (signal AC 0, VDD AC 1)",
                                    "convention": "SKY130-ngspice"}}

    def design0_params(self) -> dict:
        P = {}
        for i, c, el, tok in self.dut:
            if c == "X":
                kw = {t.split("=")[0].upper(): t.split("=")[1] for t in tok if "=" in t}
                for k in ("W", "L"):
                    if k in kw:
                        P["%s.%s" % (el, k)] = float(si(kw[k]))          # um, as written
            elif c in ("R", "C"):
                P["%s.%s" % (el, c)] = to_verb(c, si(tok[3]))
            elif c == "I":
                P["%s.I" % el] = to_verb("I", si(tok[4]))
        return {"params": P}

    def _bench_line(self) -> str:
        return "NGSPICE 44.2  SkyWater sky130 tt  row testbench (VDD 1.8 V, input DC 0.9 V)  output %s" % self.out_node

    def _netlist(self, d: dict) -> str:
        from .env import pdk_root
        P = d["params"]
        lines = list(self.lines)
        for i, c, el, tok in self.dut:
            t = list(tok)
            if c == "X":
                for j, x in enumerate(t):
                    if "=" in x and x.split("=")[0].upper() in ("W", "L"):
                        k = x.split("=")[0].upper()
                        t[j] = "%s=%s" % (x.split("=")[0], repr(float(P["%s.%s" % (el, k)])))
            elif c in ("R", "C"):
                t[3] = repr(to_si(c, P["%s.%s" % (el, c)]))
            elif c == "I":
                t[4] = repr(to_si("I", P["%s.I" % el]))
            lines[i] = " ".join(t)
        body = []
        for line in lines:
            s = line.strip()
            if s.lower().startswith(".control"):
                break
            if s.lower().startswith(".lib"):
                lib = os.path.join(pdk_root(), "sky130A", "libs.tech", "ngspice", "dopt_tt.lib.spice")
                body.append('.include "%s"' % lib)
                continue
            if re.match(r"^VDD\s", s, re.IGNORECASE):
                body.append(re.sub(r"\bAC\s+\S+", "AC 0", line, flags=re.IGNORECASE))
                continue
            body.append(line)
        o = self.out_node
        body += [".control", "set wr_singlescale", "option numdgt=7", "op",
                 "let q_idd = -i(vdd)", "print q_idd", "let q_vout = v(%s)" % o, "print q_vout",
                 "ac dec 50 1e-4 10e9", "wrdata ac.txt vdb(%s) vp(%s)" % (o, o),
                 "alter @vsig[acmag] = 0", "alter @vdd[acmag] = 1",
                 "ac dec 10 1 1e6", "wrdata psrr.txt vdb(%s)" % o, "quit", ".endc", ".end"]
        return "\n".join(body)

    def _metrics(self, d: dict):
        import numpy as np
        from .env import _read_wrdata, ngspice_path, ugf_pm
        tmp = tempfile.mkdtemp(prefix="sr_")
        try:
            with open(os.path.join(tmp, ".spiceinit"), "w") as fh:
                fh.write("set ngbehavior=hsa\nset ng_nomodcheck\nset skywaterpdk\nset num_threads=1\n")
            with open(os.path.join(tmp, "tb.cir"), "w") as fh:
                fh.write(self._netlist(d))
            p = subprocess.run([ngspice_path(), "-b", "tb.cir"], cwd=tmp, capture_output=True, text=True, timeout=300)
            ac, ps = _read_wrdata(os.path.join(tmp, "ac.txt")), _read_wrdata(os.path.join(tmp, "psrr.txt"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        vals = {"dc_gain_dB": None, "ugf_Hz": None, "phase_margin_deg": None, "power_W": None}
        mm = {m.group(1): float(m.group(2)) for m in
              re.finditer(r"^\s*(q_\w+)\s*=\s*([-+0-9.eE]+)\s*$", p.stdout, re.MULTILINE)}
        if ac is None or "q_idd" not in mm:
            err = [l for l in (p.stdout + p.stderr).splitlines() if re.search(r"error|fail", l, re.I)]
            return vals, {}, "ngspice: no operating point / AC result (%s)" % (err[0].strip() if err else "no output")
        f, db, ph = ac[:, 0], ac[:, 1], np.degrees(ac[:, 2])
        ugf, pm = ugf_pm(f, db, ph)
        vals.update({"dc_gain_dB": float(db.max()), "ugf_Hz": ugf, "phase_margin_deg": pm,
                     "power_W": float(mm["q_idd"] * 1.8)})
        lines = ["output DC %s V; gain at 1 Hz %s dB; PSRR (supply to output) at 1 kHz %s dB" % (
            _f(mm.get("q_vout"), 5), _f(db[0]), _f(None if ps is None else float(np.interp(3.0, np.log10(ps[:, 0]), ps[:, 1]))))]
        return vals, {"extra_lines": lines}, None

    def fill_limits(self, pool: List[Tuple[str, dict]], rnd) -> Tuple[List[dict], Optional[str]]:
        """The release has no specifications. The T1 generator's rule: the reference is the pool
        design with PM >= 45 deg, gain >= 5 dB and the best gain + 20 log10(UGF) - 10 log10(power);
        gain >= floor(ref - U(0.5, 4)) dB (so >= 1 dB), UGF >= ref x U(0.6, 0.95),
        PM >= floor(min(60, ref - U(0.5, 3))) deg. Returns (constraints, reference key or None)."""
        ok = [(k, v) for k, v in pool
              if all(v.get(m) is not None for m in ("dc_gain_dB", "ugf_Hz", "phase_margin_deg", "power_W"))
              and v["phase_margin_deg"] >= 45.0 and v["dc_gain_dB"] >= 5.0 and v["ugf_Hz"] > 0 and v["power_W"] > 0]
        if not ok:
            return [dict(c) for c in self.problem["constraints"]], None
        ref_k, ref = max(ok, key=lambda kv: kv[1]["dc_gain_dB"] + 20 * math.log10(kv[1]["ugf_Hz"])
                         - 10 * math.log10(kv[1]["power_W"]))
        ref_k = hashlib.sha256(ref_k.encode()).hexdigest()[:16]
        rule = "T1 generator rule: just inside the group's best PM-qualified gain-UGF-power design (ref %s)" % ref_k
        new = {"dc_gain_dB": float(math.floor(ref["dc_gain_dB"] - rnd.uniform(0.5, 4))),
               "ugf_Hz": float("%.3g" % (ref["ugf_Hz"] * rnd.uniform(0.6, 0.95))),
               "phase_margin_deg": float(math.floor(min(60.0, ref["phase_margin_deg"] - rnd.uniform(0.5, 3))))}
        out = []
        for c in self.problem["constraints"]:
            c = dict(c)
            if c.get("limit") is None and c["name"] in new:
                c["limit"], c["limit_rule"] = new[c["name"]], rule
            out.append(c)
        return out, ref_k


ENV_BY_FORMAT["netlist_json"] = Sky130RowEnv


# ════════════════════════════════════════════════════════════════════════════
# AnalogGym LDOs on AnalogGym's own benches (ldo_*_acdc.cir + ldo_*_tran.cir, run as released)
# ════════════════════════════════════════════════════════════════════════════

ANALOGGYM_ROOT = os.environ.get("DOPT_ANALOGGYM", "/trace/home/wxu2/dopt/data/src/AnalogGym/AnalogGym")


class AnalogGymLdoEnv(ParamBenchEnv):
    """AnalogGym's LDO testbenches with three edits: the subcircuit and parameter includes point
    at this design, the model includes are the pinned sky130 tt library, and the per-device
    operating-point dump (dev_params include) is dropped. Every metric is the bench's own
    meas / let output (LR, LNR, power at both loads, offset, PSRR, GBW, PM, under/overshoot)."""
    BOUNDS = {"W": (0.42, 200.0), "L": (0.15, 20.0), "M": (1, 2000), "I": (0.05, 500.0),
              "V": (0.0, 1.8), "C": (0.01, 100.0), "R": (0.01, 10000.0), "CN": (1, 2000), "RN": (1, 500)}

    def load(self, problem: dict) -> None:
        super().load(problem)
        src = self.source_design(problem)
        self.netlist = src["netlist"]
        self.circuit = src.get("circuit") or re.search(r"^\.subckt\s+(\S+)", self.netlist, re.I | re.M).group(1)
        self.fixed, self.tied = {}, {}
        for p, v in src["params"].items():
            sv = str(v)
            try:
                val = si(sv)
            except ValueError:
                self.tied[p] = sv
                continue
            m = re.match(r"([WLM])_(\w+)$", p)
            if m and not p.startswith("M_C") and not p.startswith("M_R"):
                k, dev = m.group(1), m.group(2)
                self.kinds[p], self.owner[p] = k, dev
                mm = re.search(r"^\s*X%s\s.*?(sky130_fd_pr__[np]fet\w*)" % re.escape(dev), self.netlist, re.I | re.M)
                if mm:
                    self.dtype[dev] = "pfet" if "pfet" in mm.group(1) else "nfet"
            elif p in ("Vb", "Vb1", "Vb2"):
                self.kinds[p], self.owner[p] = "V", p
            elif p == "current_0_bias":
                self.kinds[p], self.owner[p] = "I", "Ib"
            elif p.startswith("M_C"):
                self.kinds[p], self.owner[p] = "CN", p[2:]
            elif p.startswith("M_R"):
                self.kinds[p], self.owner[p] = "RN", p[2:]
            else:
                self.fixed[p] = sv
        tbdir = os.path.join(ANALOGGYM_ROOT, "Low Dropout Regulator", "ldo_spice_testbench")
        self.tb_acdc = open(os.path.join(tbdir, "%s_acdc.cir" % self.circuit)).read().replace("\r", "")
        self.tb_tran = open(os.path.join(tbdir, "%s_tran.cir" % self.circuit)).read().replace("\r", "")
        self.solver = {"name": "ngspice", "version": "44.2",
                       "settings": {"pdk": "sky130A volare c6d73a35 tt (dopt_tt.lib.spice)",
                                    "testbench": "AnalogGym %s_acdc.cir + %s_tran.cir (includes repointed)"
                                                 % (self.circuit, self.circuit),
                                    "convention": "SKY130-ngspice"}}

    def design0_params(self) -> dict:
        P = self.source_design(self.problem)["params"]
        return {"params": {p: to_verb(k, si(str(P[p]))) for p, k in self.kinds.items()}}

    def _bench_line(self) -> str:
        return "NGSPICE 44.2  SkyWater sky130 tt  AnalogGym LDO benches (ACDC + Tran)  %s" % self.circuit

    def _patch(self, tb: str, lib: str) -> str:
        out, lib_done = [], False
        for line in tb.splitlines():
            s = line.strip()
            low = s.lower()
            if low.startswith(".include") and "dev_params" in low:
                continue
            if low.startswith(".include") and "mosfet_model" in low:
                if not lib_done:
                    out.append('.include "%s"' % lib)
                    lib_done = True
                continue
            if low.startswith(".include") and "_vars.spice" in low:
                out.append('.include "vars.spice"')
                continue
            if low.startswith(".include") and low.endswith(".txt"):
                out.append('.include "dut.spice"')
                continue
            if low.startswith("plot"):
                continue
            out.append(line)
        return "\n".join(out)

    def _metrics(self, d: dict):
        from .env import ngspice_path, pdk_root
        lib = os.path.join(pdk_root(), "sky130A", "libs.tech", "ngspice", "dopt_tt.lib.spice")
        tmp = tempfile.mkdtemp(prefix="ldo_")
        vals_raw = {}
        try:
            with open(os.path.join(tmp, ".spiceinit"), "w") as fh:
                fh.write("set ngbehavior=hsa\nset ng_nomodcheck\nset skywaterpdk\nset num_threads=1\n")
            with open(os.path.join(tmp, "dut.spice"), "w") as fh:
                fh.write(self.netlist)
            lines = [".param %s=%s" % (p, repr(to_si(k, d["params"][p]))) for p, k in sorted(self.kinds.items())]
            lines += [".param %s=%s" % (p, v) for p, v in sorted(self.fixed.items())]
            lines += [".param %s=%s" % (p, v) for p, v in self.tied.items()]
            with open(os.path.join(tmp, "vars.spice"), "w") as fh:
                fh.write("\n".join(lines) + "\n")
            for name, tb in (("acdc.cir", self.tb_acdc), ("tran.cir", self.tb_tran)):
                with open(os.path.join(tmp, name), "w") as fh:
                    fh.write(self._patch(tb, lib))
                p = subprocess.run([ngspice_path(), "-b", name], cwd=tmp, capture_output=True, text=True, timeout=600)
                for m in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([-+0-9.eE]+)", p.stdout, re.M):
                    vals_raw[m.group(1).lower()] = float(m.group(2))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        g = vals_raw.get

        def pm(x):
            return None if x is None else (x if 0 <= x <= 180 else 0.0)

        def worst(xs, fn):
            xs = [x for x in xs if x is not None]
            return fn(xs) if xs else None

        vals = {"load_regulation": g("lr"),
                "line_regulation": worst([g("lnr1"), g("lnr2")], max),
                "psrr_dB": worst([g("dcpsrp1"), g("dcpsrp2")], max),
                "power_maxload_W": g("power1"), "power_minload_W": g("power2"),
                "offset_V": worst([None if g("vos1") is None else abs(g("vos1")),
                                   None if g("vos2") is None else abs(g("vos2"))], max),
                "gbw_Hz": worst([g("gain_bandwidth_product1"), g("gain_bandwidth_product2")], min),
                "phase_margin_deg": worst([pm(g("phase_margin1")), pm(g("phase_margin2"))], min),
                "undershoot_V": g("v_undershoot"),
                "overshoot_V": None if g("v_overshoot") is None else abs(g("v_overshoot"))}
        lines = ["AnalogGym bench outputs: " + "; ".join("%s %s" % (k, _f(v)) for k, v in sorted(vals_raw.items())
                                                        if k in ("lr", "lnr1", "lnr2", "power1", "power2", "vos1",
                                                                 "vos2", "dcpsrp1", "dcpsrp2", "dcgain1", "dcgain2",
                                                                 "gain_bandwidth_product1", "gain_bandwidth_product2",
                                                                 "phase_margin1", "phase_margin2", "v_undershoot",
                                                                 "v_overshoot"))]
        if vals["power_minload_W"] is None and vals["power_maxload_W"] is None:
            return vals, {"extra_lines": lines}, "ngspice: AnalogGym LDO bench produced no results"
        return vals, {"extra_lines": lines}, None

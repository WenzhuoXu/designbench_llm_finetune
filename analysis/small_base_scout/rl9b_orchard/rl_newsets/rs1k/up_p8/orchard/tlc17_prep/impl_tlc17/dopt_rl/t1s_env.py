"""T1s (stage 16 T1 wider pool, 12-24; REV16_ORDER.md "T1 wider pool"): SLIC's Standard training tasks as published, on the harness interface.

Scope: method and data only.

Statement   the task's four published targets and nothing else: no objective (the minimum-power objective the ingest had added is gone from the
            problem, the prompt and the reading). A design meets the task by SLIC's own success rule (slic-agent@6f26623 circuitop/rewards.py
            evaluate_constraint_specs with the presets' 5 % tolerances, plus the environment's positive-gain gate, circuitop/env.py:624):
              gain (differential when the topology has one)  >= target - .05 |target|, in-band flatness <= 6 dB
              power          <= target + .05 |target|
              bandwidth      >= target - .05 |target|, flatness <= 6 dB
              phase margin   .95 min .. 1.05 max, flatness <= 6 dB; no 0 dB crossing passes when SLIC reports stable_no_crossing
              a gain that is not positive or a reading SLIC reports as not valid meets nothing
            The constraint limits carry the tolerance, so margin >= 0 is SLIC's pass and design_violation sees the same boundary.
Objective   the harness orders feasible designs by a number; a design that meets the task carries the constant 0.0, never printed
            (problem["objective"]["none"]; the wording of dopt.context is changed below for such problems only).
Design      every sizable parameter of the task. The stored SlicEnv reads the M0_w form only; the op-amp netlists name theirs w_MM12, one
            parameter for all devices of a group (MM1, MM2), which left bias current and capacitor editable alone. Here a group is one
            element, named as in the netlist, and the printout lists its devices.
Ranges      SLIC's own (paper Table 5 = circuitop/state_utils.py TECH_GEOMETRY_BOUNDS and TOPOLOGY_L_MAX_UM_65NM): W and L only. SLIC states no
            range for resistor, capacitor and bias current: these take any positive value.
Importing this module registers family "T1s".
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from dopt import context as CX
from dopt.env import ArgSpec, ConstraintValue, Result, VerbSpec, fmt_num
from dopt.families import register
from dopt.families.common import MISSING, constraint, num
from dopt.families.t1_analog import records as RC
from dopt.families.t1_analog.topology import si

TOL = 0.05                                     # every *_relative_tolerance of SLIC's constraint presets
FLAT_DB = 6.0                                  # rewards.py in-band flatness gate
W_UM = (0.045, 500.0)
L_UM = (0.045, 100.0)
L_MAX_UM_65NM = {                              # state_utils.TOPOLOGY_L_MAX_UM_65NM
    "common_gate_amplifier_with_resistive_load": 2.5,
    "common_gate_amplifier_with_resistive_load_pmos_input": 2.5,
    "common_source_amplifier_with_resistive_load_pmos_input": 2.5,
    "common_source_amplifier_with_resistive_load": 6.0,
    "common_source_amplifier_with_diode_connected_nmos_load_pmos_input": 6.0,
    "common_source_resistive_degeneration_with_resistive_load": 15.0,
    "common_source_amplifier_with_current_source_load_pmos_input": 40.0,
    "common_source_resistive_source_degeneration_with_current_source_load": 40.0,
    "common_source_resistive_source_degeneration_with_current_source_load_pmos_input": 40.0,
}
OBJ = {"name": "none", "units": "", "direction": "min", "none": True}
GROUP = re.compile(r"^([wl])_(MM\w+)$")
NAMES = ("gain_dB", "bandwidth_MHz", "phase_margin_deg", "phase_margin_deg_max", "power_uW")
EXTRA = (("offset", "offset_v", "V"), ("CMRR", "cmrr_db", "dB"), ("PSRR+", "psrr_plus_db", "dB"), ("PSRR-", "psrr_minus_db", "dB"))
OP_HEAD = ("device", "type", "id[uA]", "vgs[V]", "vds[V]", "vth[V]", "vdsat[V]", "gm[uS]", "gds[uS]", "region")
OP_W = (12, 6, 9, 8, 8, 8, 8, 9, 9, 1)


def limits(targets: Dict[str, float]) -> List[dict]:
    """The constraint list: published target and the limit SLIC's rule passes at (its own float expressions)."""
    t = targets
    return [{"name": "gain_dB", "op": ">=", "limit": t["gain_dB"] - abs(t["gain_dB"]) * TOL, "target": t["gain_dB"], "units": "dB"},
            {"name": "bandwidth_MHz", "op": ">=", "limit": t["bandwidth_MHz"] - abs(t["bandwidth_MHz"]) * TOL, "target": t["bandwidth_MHz"], "units": "MHz"},
            {"name": "phase_margin_deg", "op": ">=", "limit": t["phase_margin_deg"] * (1 - TOL), "target": t["phase_margin_deg"], "units": "deg"},
            {"name": "phase_margin_deg_max", "op": "<=", "limit": t["phase_margin_deg_max"] * (1 + TOL), "target": t["phase_margin_deg_max"], "units": "deg"},
            {"name": "power_uW", "op": "<=", "limit": t["power_uW"] + abs(t["power_uW"]) * TOL, "target": t["power_uW"], "units": "uW"}]


def brief(stored: str) -> str:
    """The ingest's brief up to its specifications, then what the CONSTRAINTS line holds and when a reading counts; no number, no objective."""
    head, sep, _tail = stored.partition("\nSpecifications:\n")
    assert sep, "brief without a specification block"
    out = [head, "The limits in CONSTRAINTS are the task's published targets with SLIC's 5 % tolerance included."]
    out.append("A reading meets no target when the gain is not positive. Gain, bandwidth and phase margin do not count when the "
               "in-band flatness exceeds 6 dB. A stable response without a 0 dB crossing meets the phase margin.")
    return "\n".join(out)


def problem_of(rec: dict) -> dict:
    """The T1s problem of one stored T1 record (T1_filled_slic_sweep6k.jsonl.gz); reading0 is filled by the admission."""
    cons = limits({c["name"]: float(c["limit"]) for c in rec["constraints"]})
    s = rec["source"]
    p = {"problem_id": "T1s:" + s["row_id"], "family": "T1s", "split": rec["split"], "group_id": rec["group_id"],
         "source": {k: s.get(k) for k in ("name", "url", "licence", "row_id", "revision", "file", "cohort", "start_class", "goal_level")},
         "solver": rec["solver"], "convention": rec["convention"], "brief_text": brief(rec["brief_text"]), "grammar_id": "T1s.sizing.v1",
         "spec": rec["spec"], "meta": {k: v for k, v in (rec.get("meta") or {}).items() if k == "tech_node"},
         "objective": dict(OBJ), "constraints": cons, "budget_B": int(rec["budget_B"]), "think_budget_tokens": int(rec["think_budget_tokens"]),
         "prior_evals": []}
    env = T1sEnv()
    env.load(p)
    p["design0"] = env.design0_params()
    return p


def full_design(problem: dict, stored: dict) -> dict:
    """A design of the stored SlicEnv (its own parameters only) on this task's full parameter table."""
    return {"params": dict(problem["design0"]["params"], **stored["params"])}


class T1sEnv(RC.SlicEnv):
    family = "T1s"

    def load(self, problem: dict) -> None:
        super().load(problem)
        self.members: Dict[str, List[str]] = {}
        for dev, plist in (self.source_design(problem).get("tunable") or {}).items():
            for p in plist:
                m = GROUP.match(p)
                if m:
                    self.kinds[p], self.owner[p] = m.group(1).upper(), m.group(2)
                    self.fixed.pop(p, None)
                    q = self.members.setdefault(m.group(2), [])
                    if dev not in q:
                        q.append(dev)
                    t = re.search(r"\)\s*(\w+)\s[^\n]*\b%s\b" % re.escape(p), self.netlist)
                    if t:
                        self.dtype[m.group(2)] = "pfet" if t.group(1).lower().startswith("p") else "nfet"
                elif p not in self.kinds:
                    raise ValueError("%s: sizable parameter %s has no kind" % (problem["problem_id"], p))
        lmax = L_MAX_UM_65NM.get(self.topology, L_UM[1]) if self.tech_node == "65nm" else L_UM[1]
        self.bounds = {"W": W_UM, "L": (L_UM[0], lmax)}
        bad = {k for k in self.kinds.values()} - {"W", "L", "R", "C", "I"}
        if bad:
            raise ValueError("%s: parameter kinds %s" % (problem["problem_id"], sorted(bad)))
        if not (problem.get("objective") or {}).get("none"):
            raise ValueError("T1s problem with an objective")

    # ── verbs of the stored SlicEnv ──
    def grammar(self) -> List[VerbSpec]:
        devs = tuple(self.devices())
        dv, out = ArgSpec("device", "enum", choices=devs), []
        for k, name, doc in (("W", "SET_W", "set the gate width of the device"), ("L", "SET_L", "set the gate length of the device")):
            if k in self.kinds.values():
                out.append(VerbSpec(name, (dv, ArgSpec(k.lower(), "float", "um", *self.bounds[k])), doc))
        for verb, k, unit, doc in (("SET_BIAS", "I", "uA", "set a bias current"), ("SET_CC", "C", "pF", "set a capacitor"),
                                   ("SET_RZ", "R", "kohm", "set a resistor")):
            els = tuple(self.elements((k,)))
            if els:
                out.append(VerbSpec(verb, (ArgSpec("element", "enum", choices=els), ArgSpec("value", "float", unit, doc="positive")), doc))
        if len(devs) > 1:
            out.append(VerbSpec("MATCH", (ArgSpec("devA", "enum", choices=devs), ArgSpec("devB", "enum", choices=devs)),
                                "give devB the W and L of devA (same transistor type)"))
        return out

    def apply_edit(self, d: dict, e) -> Tuple[Optional[dict], Optional[str]]:
        k = {"SET_W": "W", "SET_L": "L", "SET_BIAS": "I", "SET_CC": "C", "SET_RZ": "R"}.get(e.verb)
        if k is None:
            return super().apply_edit(d, e)                       # MATCH
        p, v = self.param_of(e.args[0], k), float(e.args[1])
        if p is None:
            return None, "%s has no %s parameter" % (e.args[0], k)
        if k in self.bounds:
            lo, hi = self.bounds[k]
            if not lo <= v <= hi:
                return None, "%s %s: %g um outside %g..%g" % (e.verb, e.args[0], v, lo, hi)
        elif not (math.isfinite(v) and v > 0.0):
            return None, "%s %s: the value must be positive" % (e.verb, e.args[0])
        d["params"][p] = v
        return d, None

    # ── solve: SLIC's evaluator and SLIC's success rule ──
    def _solve(self, d: dict) -> Result:
        params = {p: str(v) for p, v in self.fixed.items()}
        for p, v in d["params"].items():
            params[p] = repr(float(v)) + RC._SLIC_SUFFIX[self.kinds[p]]
        out = RC.SlicWorker.get().call({"topology": self.topology, "netlist": self.netlist, "params": params, "tech_node": self.tech_node})
        if not out.get("ok"):
            return self.failure_result("SLIC evaluator error: %s" % out.get("error"))
        m = out["metrics"]
        gain = m.get("differential_gain_db")
        gain = m.get("gain_dB") if gain is None else gain
        flat, pm, st = m.get("inband_flatness_db"), m.get("phase_margin_deg"), m.get("phase_margin_status")
        vals = {"gain_dB": gain, "power_uW": m.get("power_uW"), "bandwidth_MHz": m.get("bandwidth_MHz"), "phase_margin_deg": pm}
        lines = ["; ".join(["bandwidth kind %s" % m.get("bandwidth_kind"), "in-band flatness %s dB" % num(flat), "phase margin status %s" % st]
                           + ["%s %s %s" % (n, num(m[k]), u) for n, k, u in EXTRA if m.get(k) is not None])]     # filled for the op-amps only
        valid = bool(m.get("valid", True))
        if not valid:
            lines.append("SLIC evaluator: %s (%s)" % (m.get("error_type") or "not valid", str(m.get("feedback") or "")[:200]))
        native = {"extra_lines": lines, "slic_seconds": out.get("seconds"), "op": RC._slic_op(out.get("op_data")), "values": vals,
                  "eval": {"valid": valid, "inband_flatness_db": flat, "phase_margin_status": st}}
        if not valid and gain is None and vals["power_uW"] is None:
            return self.failure_result("SLIC simulation not valid: %s" % (m.get("error_type") or m.get("feedback")), native=native)
        cons, why = verdict(self.problem["constraints"], vals, valid, flat, st)
        native["not_counted"] = why
        feas = all(c.satisfied for c in cons)
        return Result(0.0 if feas else None, cons, feas, {"native": native}, None, 0.0)

    # ── printouts ──
    def render(self, res: Result) -> str:
        n = res.diagnostics.get("native") or {}
        out = [self._bench_line()]
        if n.get("op"):
            out.append("OPERATING POINT")
            keep = [i for i in range(10) if i not in (1, 9) or any(r[i] not in (None, "", "-") for r in n["op"])]     # SLIC fills no type, no region
            for r in [OP_HEAD] + [[r[0], r[1]] + [num(x) for x in r[2:9]] + [r[9] or "-"] for r in n["op"]]:
                out.append(" ".join("%-*s" % (OP_W[i], r[i]) for i in keep).rstrip())
        if n.get("values"):
            out.append("MEASUREMENTS: " + "; ".join("%s %s" % (k, num(v)) for k, v in sorted(n["values"].items())))
        out += n.get("extra_lines") or []
        if res.failure:
            out.append("SIMULATION FAILED: %s" % res.failure)
        why = n.get("not_counted") or {}
        for c in res.constraints:
            if c.name in why:
                out.append("%-28s %s %s : %s" % (c.name, c.op, fmt_num(c.limit), why[c.name]))
            else:
                out.append("%-28s %s %s : %s %s (margin %+.4f)" % (c.name, c.op, fmt_num(c.limit), fmt_num(c.value), "ok" if c.satisfied else "VIOLATED", c.margin))
        out.append("FEASIBLE: %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def describe(self, d: dict) -> str:
        s = super().describe(d)
        g = ["%s = %s" % (k, ", ".join(v)) for k, v in sorted(self.members.items()) if len(v) > 1 or not v[0].endswith("." + k)]
        return s + ("\nDEVICE GROUPS (one W and L each): " + "; ".join(g) if g else "")


def verdict(spec: List[dict], vals: dict, valid: bool, flat, status) -> Tuple[List[ConstraintValue], Dict[str, str]]:
    """SLIC's pass / fail per target as constraint margins; {name: reason} of the lines whose measured value does not count."""
    gain = vals["gain_dB"]
    dead = "no gain measured" if gain is None else "the reading is not valid" if gain > 0 else "the gain is not positive"
    ok = valid and gain is not None and math.isfinite(gain) and gain > 0.0
    peak = flat is not None and float(flat) > FLAT_DB
    cons, why = [], {}
    for c in spec:
        n, v = c["name"], vals[c["name"].replace("_deg_max", "_deg")]
        if not ok and not (n == "gain_dB" and gain is not None and (valid or gain <= 0.0)):
            v, why[n] = None, "not met (%s)" % dead
        elif ok and peak and n != "power_uW":
            v, why[n] = None, "not met (in-band flatness %s dB exceeds 6 dB)" % num(flat)
        elif ok and v is None and n.startswith("phase_margin") and status == "stable_no_crossing" and flat is not None:
            cons.append(ConstraintValue(n, c["op"], MISSING if c["op"] == ">=" else -MISSING, float(c["limit"]), 0.0, c["units"]))
            why[n] = "ok (stable, no 0 dB crossing)"
            continue
        elif v is None:
            why[n] = "not met (not measured)"
        cons.append(constraint(n, c["op"], v, c["limit"], c["units"]))
    return cons, why


# ── dopt.context for problems without an objective ──
_ORIG = {n: getattr(CX, n) for n in ("_obj_line", "_incumbent_line", "_result_text", "system_text")}
_END = "Your result is the best feasible design in the tree at that point."


def _none(p: dict) -> bool:
    return bool((p.get("objective") or {}).get("none"))


def _obj_line(p) -> str:
    if not _none(p):
        return _ORIG["_obj_line"](p)
    return "CONSTRAINTS: " + "; ".join(f"{c['name']} {c['op']} {fmt_num(c['limit'])} {c['units']}" for c in p["constraints"])


def _incumbent_line(ep) -> str:
    inc = ep.incumbent()
    if not _none(ep.problem) or inc is None:
        return _ORIG["_incumbent_line"](ep)
    return f"INCUMBENT: #{inc.id} (feasible)"


def _result_text(ep, r, full: bool) -> str:
    s = _ORIG["_result_text"](ep, r, full)
    if _none(ep.problem) and r["outcome"]["kind"] in ("solve", "divergence", "archive") and not full:
        n = ep.nodes[r["outcome"]["node"]]
        s = s.replace(f" | {ep.problem['objective']['name']} {CX._obj_txt(ep, n.result)}", "", 1)
    return s


def system_text(ep) -> str:
    s = _ORIG["system_text"](ep)
    if _none(ep.problem):
        assert s.count(_END) == 1
        s = s.replace(_END, "Your result is a feasible design in the tree.")
    return s


CX._obj_line, CX._incumbent_line, CX._result_text, CX.system_text = _obj_line, _incumbent_line, _result_text, system_text
register("T1s", T1sEnv)

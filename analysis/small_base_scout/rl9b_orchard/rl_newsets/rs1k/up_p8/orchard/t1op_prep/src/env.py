"""T1pub: the AnalogGym amplifier benchmark as published (arXiv 2409.08534v1, repository commit 0a9d1390), one
problem per released circuit. It replaces the v4 T1 generator problems (amplifiers and LDOs).

Problem (as the paper states it):
    maximise FOML + FOMS, FOML = SR [V/us] * CL [pF] / P [mW], FOMS = GBW [MHz] * CL [pF] / P [mW]   (Eq. 3)
    subject to the 11 limits of Eq. 5: 45 <= PM <= 90 deg, gain > 100 dB, Ts < 1 us, PSRR+ < -60 dB,
        PSRR- < -60 dB, CMRR < -60 dB, vn < 1 mVrms, |vos| < 0.5 mV, TC < 100 ppm/C, area < 500
    design variables: the circuit's released design-variable file; box of Eq. 7 (W 0.2-10 um, L 0.13-1 um,
        M 1-100 integer, C 1-100 pF, R 0.1-1000 kohm, I 1-40 uA), with the sky130 model floor W >= 0.42 um and
        L >= 0.15 um
    load: Table 6 CL of the circuit; process: sky130 tt (the repository's model zip)
Solver of record: agfeas_20261211/obj/sor.py as it stands (the repository's ACDC and transient benches, ngspice
44.2; DC temperature sweep -40..125 C; AC 0.1 Hz-1 GHz at 10 points per decade, GBW and PM at the first 0 dB
crossing; vn = integrated output noise of the unity buffer; transient step 0.3 -> 0.5 V at 1 us, back at 201 us,
2 ns maximum step; SR and Ts by the repository's perf_extraction_amp.py, d0 = 0.01). A design is feasible when
all 11 limits hold and the objective exists (SR, GBW and P > 0).
t1op (12-28): a reading carries the simulator's operating point of every transistor; MOSFET groups that share a
role name are separate devices (MOSFET_<a>_<b>_<role>), all counted in the area.

Native verbs (each writes values exactly or is refused; a value outside the Eq. 7 box is refused, never clipped):
    SET_W(device, w um)   SET_L(device, l um)   SET_M(device, m)   SET_BIAS(source, uA)   SET_CC(cap, pF)
    SET_RZ(res, kohm)     MATCH(devA, devB)
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from ...env import ArgSpec, Edit, Result, VectorSpace, VerbSpec
from ..common import FamilyEnv, constraint, make_record, num, static_problem, witness_entry

FAMILY = "T1pub"
BUDGET_B = 40
AGFEAS = os.environ.get("DOPT_AGFEAS", "/project/community/wxu2/dopt_b1_9b/lab27/t1op/stack/agfeas")
# Table 6 loads, pF (paper; sor.CL_PF)
CIRCUITS = {"Alfio_RAFFC_Pin_3": 500, "Fan_SMC_Pin_3": 120, "HoiLee_AFFC_Pin_3": 120, "Leung_DFCFC1_Pin_3": 100,
            "Leung_DFCFC2_Pin_3": 100, "Leung_NMCF_Pin_3": 100, "Leung_NMCNR_Pin_3": 100, "Peng_ACBC_Pin_3": 500,
            "Peng_IAC_Pin_3": 150, "Qu2017_AZC_Pin_3": 18000, "Ramos_PFC_Pin_3": 130, "Sau_CFCC_Pin_3": 500,
            "Yan_AZ_Pin_3": 15000}
ORDER = sorted(CIRCUITS)
# Eq. 7 box with the sky130 floor, in verb units (um, um, count, pF, kohm, uA)
BOX = {"W": (0.42, 10.0), "L": (0.15, 1.0), "M": (1, 100), "C": (1.0, 100.0), "R": (0.1, 1000.0), "I": (1.0, 40.0)}
UNIT = {"W": "um", "L": "um", "M": "", "C": "pF", "R": "kohm", "I": "uA"}
TO_NET = {"W": 1.0, "L": 1.0, "M": 1.0, "C": 1e-12, "R": 1e3, "I": 1e-6}
OBJECTIVE = {"name": "FOML+FOMS", "units": "", "direction": "max"}
# (name, metric key, op shown, limit, units) -- Eq. 5; strictness as the paper writes it is in sor's own flags
LIMITS = [("PM_min", "pm_deg", ">=", 45.0, "deg", "PM>=45"), ("PM_max", "pm_deg", "<=", 90.0, "deg", "PM<=90"),
          ("gain", "gain_dB", ">=", 100.0, "dB", "Gain>100dB"), ("Ts", "ts_us", "<=", 1.0, "us", "Ts<1us"),
          ("PSRR_pos", "psrr_pos_dB", "<=", -60.0, "dB", "PSRR+<-60dB"),
          ("PSRR_neg", "psrr_neg_dB", "<=", -60.0, "dB", "PSRR-<-60dB"),
          ("CMRR", "cmrr_dB", "<=", -60.0, "dB", "CMRR<-60dB"), ("vn", "vn_mVrms", "<=", 1.0, "mVrms", "vn<1mVrms"),
          ("vos_abs", "vos_abs_mV", "<=", 0.5, "mV", "|vos|<0.5mV"), ("TC", "tc_ppm", "<=", 100.0, "ppm/C", "TC<100ppm/C"),
          ("area", "area", "<=", 500.0, "", "Area<500")]
CONSTRAINTS = [{"name": n, "op": op, "limit": lim, "units": u, "paper": p} for n, _k, op, lim, u, p in LIMITS]
_f = num
_SOR = None


def sor():
    global _SOR
    if _SOR is None:
        sys.path.insert(0, os.path.join(AGFEAS, "obj"))
        sys.path.insert(0, AGFEAS)
        import sor as S        # noqa: E402  (the solver of record, unchanged)
        _SOR = S
    return _SOR


def op_table(A: dict, dev_of: Dict[str, str], text: str) -> List[str]:
    """One row per transistor of the unity-gain buffer xop5: the values the op deck prints (id, gm, gds in uA and uS),
    with the device name of the verbs and the multiplier expression of the netlist. A value ngspice did not print as a
    number is 'n/a'."""
    inst = {}
    for x, rest in re.findall(r"^(xm\w+)\s+\S+\s+\S+\s+\S+\s+\S+\s+sky130_fd_pr__\w+(.*)$", A["netlist"], re.I | re.M):
        g, m = re.search(r"\bl='(\w+)'", rest), re.search(r"\bm='([^']+)'", rest)
        inst[x.lower()] = (dev_of.get(g.group(1), "?") if g else "?", m.group(1) if m else "?")
    vals: Dict[str, Dict[str, float]] = {}
    for x, q, v in re.findall(r"@m\.xop5\.(xm\w+)\.m\S+\[(\w+)\]\s*=\s*([-+0-9.eE]+)", text):
        vals.setdefault(x, {})[q] = float(v)
    if not vals:
        return []
    c = lambda d, q, f, s=1.0: (f % (d[q] * s)) if q in d else "n/a"
    rows = []
    for x in sorted(inst, key=lambda s: int(re.sub(r"\D", "", s) or 0)):
        d = vals.get(x, {})
        rows.append("%-5s %-14s m=%-26s id=%suA gm=%suS gds=%suS vgs=%s vds=%s vth=%s vdsat=%s" % (
            x, inst[x][0], inst[x][1], c(d, "id", "%8.3f", 1e6), c(d, "gm", "%8.2f", 1e6), c(d, "gds", "%8.3f", 1e6),
            c(d, "vgs", "%6.3f"), c(d, "vds", "%6.3f"), c(d, "vth", "%6.3f"), c(d, "vdsat", "%6.3f")))
    return rows


def group_of(amp: str) -> str:
    return amp.split("_")[0]


def split_table() -> Dict[str, str]:
    """Held-out rule: circuits are grouped by source paper (the first token of the name); groups are taken in the
    order of sha256('T1pub|' + group) and held out whole until at least 4 circuits are held out."""
    groups = sorted({group_of(a) for a in ORDER}, key=lambda g: hashlib.sha256(("T1pub|" + g).encode()).hexdigest())
    held, out = [], {}
    for g in groups:
        if sum(1 for a in ORDER if group_of(a) in held) >= 4:
            break
        held.append(g)
    for a in ORDER:
        out[a] = "heldout" if group_of(a) in held else "train"
    return out


class PubAnalogEnv(FamilyEnv):
    family = FAMILY

    def load(self, problem: dict) -> None:
        super().load(problem)
        self.sp = problem["spec"]
        self.amp, self.cl = self.sp["amp"], float(self.sp["CL_pF"])
        S = sor()
        self.A = S.E.load_amp(self.amp)
        self.kind = dict(self.A["kinds"])                     # param -> W/L/M/C/R/I
        self.dev = {}                                         # device -> {W: param, L: param, M: param}
        self.typ = {}
        self.dev_of = {}                                      # W/L/M param -> device
        grp = {p: re.match(r"MOSFET_(\d+_\d+)_[LWM]_(\w+?)_([NP])MOS$", p) for p, k in self.kind.items() if k in "WLM"}
        nums: Dict[str, set] = {}                             # role name -> its MOSFET group numbers
        for m in grp.values():
            nums.setdefault("%s_%sMOS" % (m.group(2), m.group(3)), set()).add(m.group(1))
        for p, m in grp.items():
            name = "%s_%sMOS" % (m.group(2), m.group(3))
            if len(nums[name]) > 1:                           # several groups of one role: the number names the device
                name = "MOSFET_%s_%s" % (m.group(1), name)
            self.dev.setdefault(name, {})[self.kind[p]] = p
            self.typ[name] = m.group(3) + "MOS"
            self.dev_of[p] = name
        self.caps = sorted(p for p, k in self.kind.items() if k == "C")
        self.res = sorted(p for p, k in self.kind.items() if k == "R")
        self.bias = sorted(p for p, k in self.kind.items() if k == "I")
        self.solver = {"name": "ngspice", "version": "44.2",
                       "settings": {"benches": "AnalogGym 0a9d1390 TB_Amplifier_ACDC.cir / TB_Amplifier_Tran.cir",
                                    "corner": "sky130 tt", "CL_pF": self.cl, "tran": "tran 2n 4.01e-4 0 2n",
                                    "sr_ts": "perf_extraction_amp.py (d0 = 0.01)", "code": "agfeas_20261211/obj/sor.py, area over all MOSFET groups (t1op)"}}

    # ---------------------------------------------------------------- design
    def released_design(self) -> Tuple[dict, List[str]]:
        """The repository's design-variable file, clamped to the Eq. 7 box; returns the clamped parameter names."""
        P, clamped = {}, []
        for p, v in self.A["default"].items():
            k = self.kind[p]
            u = v / TO_NET[k]
            lo, hi = BOX[k]
            c = min(max(u, lo), hi)
            if k == "M":
                c = int(round(c))
            if abs(c - u) > 1e-12 * max(1.0, abs(u)):
                clamped.append(p)
            P[p] = c if k == "M" else float(c)
        return {"params": P}, clamped

    def net_params(self, d: dict) -> Dict[str, float]:
        return {p: (float(int(v)) if self.kind[p] == "M" else float(v) * TO_NET[self.kind[p]])
                for p, v in d["params"].items()}

    def design_from_net(self, P: Dict[str, float]) -> dict:
        """Netlist units -> verb units at 12 significant figures (a stored 1e6 * (1 + 1e-15) ohm is 1000 kohm)."""
        return {"params": {p: (int(round(v)) if self.kind[p] == "M" else float("%.12g" % (float(v) / TO_NET[self.kind[p]])))
                           for p, v in P.items()}}

    # ---------------------------------------------------------------- grammar
    def grammar(self) -> List[VerbSpec]:
        devs = tuple(sorted(self.dev))
        dv = ArgSpec("device", "enum", choices=devs)
        out = [VerbSpec("SET_W", (dv, ArgSpec("w", "float", "um", *BOX["W"])), "set the gate width of the device"),
               VerbSpec("SET_L", (dv, ArgSpec("l", "float", "um", *BOX["L"])), "set the gate length of the device"),
               VerbSpec("SET_M", (dv, ArgSpec("m", "int", "", *BOX["M"])), "set the multiplier of the device")]
        if self.bias:
            out.append(VerbSpec("SET_BIAS", (ArgSpec("source", "enum", choices=tuple(self.bias)),
                                             ArgSpec("value", "float", "uA", *BOX["I"])), "set a bias current"))
        if self.caps:
            out.append(VerbSpec("SET_CC", (ArgSpec("cap", "enum", choices=tuple(self.caps)),
                                           ArgSpec("value", "float", "pF", *BOX["C"])),
                                "set a compensation capacitor"))
        if self.res:
            out.append(VerbSpec("SET_RZ", (ArgSpec("res", "enum", choices=tuple(self.res)),
                                           ArgSpec("value", "float", "kohm", *BOX["R"])), "set a resistor"))
        out.append(VerbSpec("MATCH", (ArgSpec("devA", "enum", choices=devs), ArgSpec("devB", "enum", choices=devs)),
                            "give devB the W, L and m of devA (same transistor type)"))
        return out

    def _set(self, d: dict, p: str, val) -> Optional[str]:
        k = self.kind[p]
        lo, hi = BOX[k]
        if k == "M":
            if float(val) != int(val):
                return "%s: m must be an integer" % p
            val = int(val)
        if not (lo <= float(val) <= hi):
            return "%s: %g %s outside the Eq. 7 box %g..%g" % (p, float(val), UNIT[k], lo, hi)
        d["params"][p] = val if k == "M" else float(val)
        return None

    def apply_edit(self, d: dict, e: Edit) -> Tuple[Optional[dict], Optional[str]]:
        v, a = e.verb, e.args
        if v in ("SET_W", "SET_L", "SET_M"):
            p = self.dev[a[0]].get(v[-1])
            if p is None:
                return None, "%s has no %s parameter" % (a[0], v[-1])
            err = self._set(d, p, a[1])
            return (None, err) if err else (d, None)
        if v in ("SET_BIAS", "SET_CC", "SET_RZ"):
            err = self._set(d, a[0], a[1])
            return (None, err) if err else (d, None)
        if v == "MATCH":
            if a[0] == a[1]:
                return None, "devA and devB are the same device"
            if self.typ[a[0]] != self.typ[a[1]]:
                return None, "%s is %s, %s is %s" % (a[0], self.typ[a[0]], a[1], self.typ[a[1]])
            for k in "WLM":
                pa, pb = self.dev[a[0]].get(k), self.dev[a[1]].get(k)
                if pa and pb:
                    d["params"][pb] = d["params"][pa]
            return d, None
        return None, "unknown verb %s" % v

    def check_design(self, d: dict) -> Optional[str]:
        P = d.get("params", {})
        if set(P) != set(self.kind):
            return "a design sets exactly the circuit's %d parameters" % len(self.kind)
        for p, v in P.items():
            k = self.kind[p]
            lo, hi = BOX[k]
            if not (lo <= float(v) <= hi):
                return "%s %g outside the Eq. 7 box %g..%g %s" % (p, float(v), lo, hi, UNIT[k])
            if k == "M" and float(v) != int(v):
                return "%s must be an integer" % p
        return None

    # ----------------------------------------------------------------- solve
    def _solve(self, d: dict) -> Result:
        S = sor()
        r = S.solve(self.A, self.net_params(d), self.cl, op=True)
        M = r["metrics"]
        cons = []
        for name, key, op, lim, u, paper in LIMITS:
            val = M.get(key)
            if isinstance(val, float) and math.isnan(val):
                val = None
            cons.append(constraint(name, op, val, lim, u))
        keep = ("power_mW", "sr_V_per_us", "sr_rise_V_per_us", "sr_fall_V_per_us", "sr_edge", "gbw_Hz", "pm_deg",
                "gain_dB", "ts_us", "ts_rise_us", "ts_fall_us", "psrr_pos_dB", "psrr_neg_dB", "cmrr_dB", "vn_mVrms",
                "vos_mV", "vos_abs_mV", "tc_ppm", "area", "foml", "foms", "ptp_351_401us_mV", "vout_T_min_V",
                "vout_T_max_V")
        native = {"metrics": {k: M.get(k) for k in keep}, "met": r.get("met"), "op": op_table(self.A, self.dev_of, r.get("op_text") or ""),
                  "cpu_s": round(float(r.get("cpu_s") or 0.0), 2), "errors": (r.get("errors") or [])[:3],
                  "CL_pF": self.cl}
        obj = r.get("objective")
        if obj is None or not math.isfinite(obj):
            return Result(None, cons, False, {"native": native},
                          "no objective (%s)" % (r.get("no_objective_reason") or "solver failure"), 0.0)
        return Result(float(obj), cons, bool(r["feasible"]), {"native": native}, None, 0.0)

    # ---------------------------------------------------------------- render
    def render(self, res: Result) -> str:
        n = res.diagnostics.get("native") or {}
        M = n.get("metrics") or {}
        out = ["NGSPICE 44.2  sky130 tt  VDD 1.8 V  VCM 0.45 V  CL %s pF  (AnalogGym benches)" % _f(n.get("CL_pF"))]
        if n.get("op"):
            out.append("OPERATING POINT (unity-gain buffer copy, 27 C)")
            out += ["  " + s for s in n["op"]]
        g = lambda k, s=1.0, sig=4: _f(None if M.get(k) is None else M[k] * s, sig)
        out.append("DC: power %s mW; offset %s mV; TC %s ppm/C (-40..125 C)" % (g("power_mW"), g("vos_mV"), g("tc_ppm")))
        out.append("AC: gain %s dB; GBW %s MHz (first 0 dB crossing); PM %s deg; PSRR+ %s dB; PSRR- %s dB; CMRR %s dB" % (
            g("gain_dB"), g("gbw_Hz", 1e-6), g("pm_deg"), g("psrr_pos_dB"), g("psrr_neg_dB"), g("cmrr_dB")))
        out.append("NOISE: integrated output noise %s mVrms (0.1 Hz - 1 GHz)" % g("vn_mVrms"))
        out.append("TRANSIENT (0.3 -> 0.5 V step): SR %s V/us (rise %s, fall %s); Ts %s us (rise %s, fall %s); "
                   "output peak-to-peak 351-401 us %s mV" % (g("sr_V_per_us"), g("sr_rise_V_per_us"), g("sr_fall_V_per_us"),
                                                             g("ts_us"), g("ts_rise_us"), g("ts_fall_us"),
                                                             g("ptp_351_401us_mV")))
        out.append("AREA %s" % g("area"))
        if res.objective is not None:
            out.append("OBJECTIVE FOML + FOMS = %s (FOML %s, FOMS %s; maximise)" % (_f(res.objective), g("foml"), g("foms")))
        else:
            out.append("NO OBJECTIVE: %s" % (res.failure or "solver failure"))
        for k in res.constraints:
            out.append("%-9s %s %s : %s %s (margin %s)" % (k.name, k.op, _f(k.limit), _f(k.value),
                                                          "ok" if k.satisfied else "VIOLATED",
                                                          "-" if k.margin is None else "%+.4f" % k.margin))
        out.append("FEASIBLE (all 11 limits and an objective): %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def describe(self, d: dict) -> str:
        P = d["params"]
        out = ["DESIGN (W, L in um; m = multiplier)"]
        for n in sorted(self.dev):
            q = self.dev[n]
            out.append("%-16s %s W %s L %s m %s" % (n, self.typ[n], _f(P.get(q.get("W"))), _f(P.get(q.get("L"))),
                                                   P.get(q.get("M"), "-")))
        rest = ["%s %s uA" % (p, _f(P[p])) for p in self.bias] + ["%s %s pF" % (p, _f(P[p])) for p in self.caps] + \
               ["%s %s kohm" % (p, _f(P[p])) for p in self.res]
        if rest:
            out.append("; ".join(rest))
        return "\n".join(out)

    # ------------------------------------------------------- comparator helpers
    def legal_edits(self, d: dict, rng=None) -> List[Edit]:
        P, out = d["params"], []
        for n in sorted(self.dev):
            for k, verb in (("W", "SET_W"), ("L", "SET_L")):
                p = self.dev[n].get(k)
                if p:
                    for fct in (0.8, 1.25):
                        v = float("%.4g" % (P[p] * fct))
                        if BOX[k][0] <= v <= BOX[k][1] and v != P[p]:
                            out.append(Edit(verb, (n, v)))
            p = self.dev[n].get("M")
            if p:
                for m in (P[p] - 1, P[p] + 1):
                    if BOX["M"][0] <= m <= BOX["M"][1]:
                        out.append(Edit("SET_M", (n, int(m))))
        for verb, ps, k in (("SET_BIAS", self.bias, "I"), ("SET_CC", self.caps, "C"), ("SET_RZ", self.res, "R")):
            for p in ps:
                for fct in (0.8, 1.25):
                    v = float("%.4g" % (P[p] * fct))
                    if BOX[k][0] <= v <= BOX[k][1]:
                        out.append(Edit(verb, (p, v)))
        return out

    def vector_space(self, d: dict) -> VectorSpace:
        names = sorted(self.kind)
        return VectorSpace(names, [float(BOX[self.kind[p]][0]) for p in names],
                           [float(BOX[self.kind[p]][1]) for p in names],
                           ["int" if self.kind[p] == "M" else "cont" for p in names], [True] * len(names))

    def to_vector(self, d: dict) -> List[float]:
        return [float(d["params"][p]) for p in sorted(self.kind)]

    def from_vector(self, x: Sequence[float], template: dict) -> dict:
        d = copy.deepcopy(template)
        for p, v in zip(sorted(self.kind), x):
            lo, hi = BOX[self.kind[p]]
            v = min(max(float(v), lo), hi)
            d["params"][p] = int(round(v)) if self.kind[p] == "M" else float("%.6g" % v)
        return d

    def brief(self) -> str:
        net = [l for l in self.A["netlist"].splitlines() if l.strip()]
        out = ["DESIGN BRIEF: size the operational amplifier %s (AnalogGym, arXiv 2409.08534) in SkyWater sky130 "
               "(1.8 V devices), corner tt." % self.amp,
               "NETLIST (subcircuit; the parameters are the design variables):"] + net
        out.append("DEVICES (one W, L, m each): " + "; ".join("%s (%s)" % (n, self.typ[n]) for n in sorted(self.dev)))
        if self.bias:
            out.append("BIAS CURRENTS (uA): " + ", ".join(self.bias))
        if self.caps:
            out.append("CAPACITORS (pF): " + ", ".join(self.caps))
        if self.res:
            out.append("RESISTORS (kohm): " + ", ".join(self.res))
        out.append("VARIABLE RANGES (paper Eq. 7; W and L floored at the sky130 model minimum): W 0.42-10 um, "
                   "L 0.15-1 um, m 1-100 (integer), C 1-100 pF, R 0.1-1000 kohm, I 1-40 uA.")
        out.append("TESTBENCH (repository benches): VDD 1.8 V, input common mode 0.45 V, load CL = %s pF (paper "
                   "Table 6). DC: power and offset at 25 C, temperature sweep -40..125 C for TC. AC: open-loop gain, "
                   "CMRR, PSRR+ and PSRR- at 0.1 Hz; GBW and PM at the first 0 dB crossing (0.1 Hz - 1 GHz). Noise: "
                   "integrated output noise of the unity-gain buffer, 0.1 Hz - 1 GHz. Transient: unity-gain buffer, "
                   "input step 0.3 -> 0.5 V at 1 us and back at 201 us; SR and settling time Ts (1 %% band) as the "
                   "repository's perf_extraction_amp.py computes them." % _f(self.cl))
        out.append("OBJECTIVE (paper Eq. 3): maximise FOML + FOMS, FOML = SR [V/us] x CL [pF] / P [mW], "
                   "FOMS = GBW [MHz] x CL [pF] / P [mW].")
        out.append("REQUIREMENTS (paper Eq. 5): 45 deg <= PM <= 90 deg; gain > 100 dB; Ts < 1 us; PSRR+ < -60 dB; "
                   "PSRR- < -60 dB; CMRR < -60 dB; vn < 1 mVrms; |vos| < 0.5 mV; TC < 100 ppm/C; area < 500 "
                   "(area = sqrt(sum L*W*m + 5e-3 * sum R[ohm] + 1085e12 * sum C[F])).")
        out.append("A design counts only if it meets all 11 requirements and has an objective (SR, GBW and power "
                   "present). INVALID: values outside the ranges; m not an integer.")
        out.append("Solver: ngspice 44.2, sky130_fd_pr models (BSIM4), the repository's model zip.")
        return "\n".join(out)


def make_problem(index: int, split: Optional[str] = None, witnesses: Optional[dict] = None, **kw) -> dict:
    """Circuit ORDER[index]. witnesses: {'ordinary': (design, construction), 'better': (design, construction)}
    supplied by the label builder (no search here)."""
    amp = ORDER[int(index)]
    sp_ = split_table()[amp]
    if split is not None and split != sp_:
        raise ValueError("%s belongs to split %s" % (amp, sp_))
    pid = "T1pub_%s" % amp.replace("_Pin_3", "")
    spec = {"amp": amp, "CL_pF": CIRCUITS[amp], "VDD": 1.8, "VCM": 0.45, "corner": "tt", "box": BOX,
            "solver_of_record": "agfeas_20261211/obj/sor.py"}
    env = PubAnalogEnv()
    env.load(static_problem(pid, FAMILY, spec, {"name": "ngspice"}, OBJECTIVE, CONSTRAINTS))
    d0, clamped = env.released_design()
    wit = {}
    for key, val in (witnesses or {}).items():
        if val is not None:
            wit[key] = witness_entry(env, val[0], val[1])
    return make_record(
        env, problem_id=pid, family=FAMILY, split=sp_, group_id="T1pub/%s" % group_of(amp),
        source={"name": "AnalogGym (arXiv 2409.08534v1; repository commit 0a9d1390): Eq. 3 objective, Eq. 5 limits, "
                        "Eq. 7 box, Table 6 load", "row_id": amp},
        generator={"name": "t1pub_analog.make_problem", "version": "v1", "index": int(index),
                   "rule": "one problem per released circuit with a netlist and a Table 6 load, Song_DACFC excluded "
                           "(not met by either attempt); held-out = whole source-paper groups in sha256('T1pub|'+group) "
                           "order until >= 4 circuits"},
        spec=spec, brief_text=env.brief(), design0=d0, objective=OBJECTIVE, constraints=CONSTRAINTS,
        validity_envelope={"design": "values inside the Eq. 7 box, integer m"}, budget_B=BUDGET_B, witnesses=wit,
        extra={"design0_rule": "repository design-variable file, clamped to the Eq. 7 box",
               "design0_clamped": clamped})

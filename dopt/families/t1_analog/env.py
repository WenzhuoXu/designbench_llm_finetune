"""T1: amplifier and LDO sizing, ngspice (>= 42) + SkyWater sky130 (open_pdks
via volare), topologies from AnalogGym (17 op-amps, 4 LDOs; BSD-3).

Amplifier problems: minimise supply power subject to open-loop DC gain,
unity-gain frequency and phase margin at the stated load (testbench after
AnalogGym's TB_Amplifier_ACDC: 1 TH / 1 TF loop break for the open-loop
response, a unity-gain buffer copy for the supply current).

LDO problems: minimise quiescent current at minimum load subject to loop gain,
phase margin at maximum and minimum load, PSRR at 1 kHz, line and load
regulation and output-voltage accuracy (testbench after AnalogGym's
ldo_*_acdc.cir).

Verbs: SET_W / SET_L / SET_M on a device group, SET_BIAS on a bias source,
SET_CC on a capacitor, SET_RZ on a resistor, MATCH(devA, devB).
"""

from __future__ import annotations

import copy
import math
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...env import ArgSpec, Edit, Result, VectorSpace, VerbSpec
from ..common import (FamilyEnv, constraint, make_record, num, seed_for, static_problem,
                      witness_entry)
from . import topology as T

FAMILY = "T1"
BUDGET_B = 40
PDK_VERSION = "sky130A volare c6d73a35f524070e85faff4a6a9eef49553ebc2b (sky130_fd_pr)"
BOUNDS = {"W": (0.42, 100.0), "L": (0.15, 20.0), "M": (1, 2000),
          "uA": (0.05, 500.0), "pF": (0.01, 100.0), "MIM10": (1, 2000), "MIM30": (1, 2000),
          "kohm": (0.01, 10000.0), "HPO": (1, 500)}
COUNT_UNITS = ("M", "MIM10", "MIM30", "HPO")
SI_SCALE = {"uA": 1e-6, "pF": 1e-12, "kohm": 1e3}
UNIT_DOC = {"pF": "pF (0.01..100)", "MIM10": "count of 10x10 um MIM units (1..2000)",
            "MIM30": "count of 30x30 um MIM units (1..2000)", "kohm": "kohm (0.01..10000)",
            "HPO": "parallel count of high-po poly units (1..500)"}
NGSPICE_PIN = "44.2"


def _unit_of_topo(topo, p: str) -> str:
    for dv in topo.devices.values():
        if p == dv.W:
            return "W"
        if p == dv.L:
            return "L"
        if p == dv.M:
            return "M"
    for t in (topo.bias, topo.caps, topo.res):
        for _n, (pp, u) in t.items():
            if pp == p:
                return u
    return "?"


def to_verb_units(unit: str, v_si: float):
    if unit in COUNT_UNITS:
        return int(round(v_si))
    return float("%.10g" % (v_si / SI_SCALE.get(unit, 1.0)))


def to_si(unit: str, v):
    if unit in COUNT_UNITS:
        return int(v)
    return float(v) * SI_SCALE.get(unit, 1.0)


def pdk_root() -> str:
    return os.environ.get("DOPT_PDK", "/trace/home/wxu2/dopt/data/pdk")


def ngspice_path() -> str:
    p = os.environ.get("DOPT_NGSPICE")
    if p:
        return p
    for c in ("/trace/home/wxu2/dopt/envs/ngspice/bin/ngspice", shutil.which("ngspice") or ""):
        if c and os.path.exists(c):
            return c
    return "ngspice"


_NG_VERSION = None


def ngspice_version() -> str:
    global _NG_VERSION
    if _NG_VERSION is None:
        try:
            out = subprocess.run([ngspice_path(), "--version"], capture_output=True, text=True,
                                 timeout=20).stdout
            m = re.search(r"ngspice-(\S+)", out)
            _NG_VERSION = m.group(1) if m else "?"
        except Exception:
            _NG_VERSION = "?"
    return _NG_VERSION


_f = num


def _read_wrdata(path: str) -> Optional[np.ndarray]:
    if not os.path.exists(path):
        return None
    rows = []
    for line in open(path):
        try:
            rows.append([float(v) for v in line.split()])
        except ValueError:
            continue
    if not rows:
        return None
    n = min(len(r) for r in rows)
    return np.asarray([r[:n] for r in rows])


AC_START_HZ = 1e-4          # the sweep starts far below the dominant pole, so ph[0] is the DC phase


def ugf_pm(f: np.ndarray, db: np.ndarray, ph_deg: np.ndarray):
    """Unity-gain frequency and phase margin of a loop / open-loop response.

    The phase is unwrapped from the first (1e-4 Hz, i.e. DC) point. The DC reference is
    ref = 180 * round(ph[0] / 180): an odd multiple of 180 deg is negative feedback, an even
    multiple (DC phase 0) is positive feedback and has no phase margin (None). At the first
    unity-gain crossing (linear in log f) PM = 180 - (ref - phase there). A PM outside
    (-180, 180] is None. No gain above 0 dB at DC, or no crossing in the sweep: (UGF, PM) None.
    A None PM fails a '>=' requirement (common.constraint)."""
    if db[0] <= 0:
        return None, None
    below = np.flatnonzero(db <= 0)
    if below.size == 0:
        return None, None
    k = int(below[0])
    lf = np.log10(f)
    t = (0 - db[k - 1]) / (db[k] - db[k - 1])
    lu = lf[k - 1] + t * (lf[k] - lf[k - 1])
    ph = np.degrees(np.unwrap(np.radians(ph_deg)))
    pu = ph[k - 1] + t * (ph[k] - ph[k - 1])
    ref = 180.0 * round(float(ph[0]) / 180.0)
    if int(round(ref / 180.0)) % 2 == 0:
        return float(10 ** lu), None
    pm = 180.0 - (ref - pu)
    if not (-180.0 < pm <= 180.0):
        return float(10 ** lu), None
    return float(10 ** lu), float(pm)


def _record_format(problem: dict) -> Optional[str]:
    sp = problem.get("spec") or {}
    d = sp.get("source_design0") or problem.get("design0") or {}
    return d.get("format") if isinstance(d, dict) else None


class AnalogEnv(FamilyEnv):
    family = FAMILY

    def load(self, problem: dict) -> None:
        fmt = _record_format(problem)
        if fmt:                                    # a W1 ingest record: its source's own bench
            from . import records as R
            kind = (problem.get("meta") or {}).get("kind")
            self.__class__ = R.AnalogGymLdoEnv if (fmt == "spice_params" and kind == "ldo") else R.ENV_BY_FORMAT[fmt]
            self.load(problem)
            return
        super().load(problem)
        self.sp = problem["spec"]
        self.topo = T.load(self.sp["topology"])
        self.cond = self.sp["conditions"]
        self.units = {p: _unit_of_topo(self.topo, p) for p in self.topo.defaults}
        self.solver = {"name": "ngspice", "version": NGSPICE_PIN,
                       "settings": {"pdk": PDK_VERSION, "corner": "tt", "temp_c": self.cond.get("TEMP", 27),
                                    "models": "dopt_tt.lib.spice (sky130 tt, 1.8 V fets + r+c)",
                                    "ac": "dec 20 0.1 Hz - 1 GHz", "convention": "SKY130-ngspice"}}

    def default_design(self) -> dict:
        """AnalogGym's sizing in the verb units (um, uA, pF, kohm, V, counts)."""
        return {"params": {p: to_verb_units(self.units[p], v) for p, v in self.topo.defaults.items()}}

    # ---------------------------------------------------------------- grammar
    def free_devices(self) -> List[str]:
        return [n for n, d in self.topo.devices.items() if d.tied_to is None]

    _UNIT_NAME = {"uA": "uA", "V": "V", "pF": "pF", "MIM10": "count of 10x10 um MIM units",
                  "MIM30": "count of 30x30 um MIM units", "kohm": "kohm",
                  "HPO": "parallel count of high-po poly units"}

    def _unit_range(self, u: str) -> Tuple[float, float]:
        return (0.0, float(self.cond["VDD"])) if u == "V" else BOUNDS[u]

    def _value_arg(self, table: dict) -> ArgSpec:
        """One range only: the ArgSpec carries it when every element shares it; otherwise the
        ArgSpec has none and the doc gives each element's own range."""
        rng = {n: self._unit_range(u) for n, (p, u) in table.items()}
        if len(set(rng.values())) == 1:
            lo, hi = next(iter(rng.values()))
            doc = "; ".join("%s in %s" % (n, self._UNIT_NAME[u]) for n, (p, u) in table.items())
            return ArgSpec("value", "float", "", float(lo), float(hi), doc=doc)
        doc = "; ".join("%s in %s, %g..%g" % (n, self._UNIT_NAME[u], rng[n][0], rng[n][1])
                        for n, (p, u) in table.items())
        return ArgSpec("value", "float", "", None, None, doc=doc)

    def grammar(self) -> List[VerbSpec]:
        devs = tuple(self.free_devices())
        dv = ArgSpec("device", "enum", choices=devs)
        out = [VerbSpec("SET_W", (dv, ArgSpec("w", "float", "um", *BOUNDS["W"])),
                        "set the gate width of every transistor in the device group"),
               VerbSpec("SET_L", (dv, ArgSpec("l", "float", "um", *BOUNDS["L"])),
                        "set the gate length of the device group"),
               VerbSpec("SET_M", (dv, ArgSpec("m", "int", "", *BOUNDS["M"])),
                        "set the multiplier (parallel devices) of the device group")]
        if self.topo.bias:
            out.append(VerbSpec("SET_BIAS", (ArgSpec("source", "enum", choices=tuple(self.topo.bias)),
                                             self._value_arg(self.topo.bias)),
                                "set a bias current or a bias voltage"))
        if self.topo.caps:
            out.append(VerbSpec("SET_CC", (ArgSpec("cap", "enum", choices=tuple(self.topo.caps)),
                                           self._value_arg(self.topo.caps)),
                                "set a compensation, feedback or output capacitor"))
        if self.topo.res:
            out.append(VerbSpec("SET_RZ", (ArgSpec("res", "enum", choices=tuple(self.topo.res)),
                                           self._value_arg(self.topo.res)),
                                "set a resistor (nulling, feedback or bias)"))
        out.append(VerbSpec("MATCH", (ArgSpec("devA", "enum", choices=devs), ArgSpec("devB", "enum", choices=devs)),
                            "give devB the W, L and m of devA (same transistor type)"))
        return out

    def apply_edit(self, d: dict, e: Edit) -> Tuple[Optional[dict], Optional[str]]:
        P, v, a = d["params"], e.verb, e.args
        if v in ("SET_W", "SET_L", "SET_M"):
            dev = self.topo.devices[a[0]]
            P[getattr(dev, v[-1])] = int(a[1]) if v == "SET_M" else float(a[1])
            return d, None
        if v in ("SET_BIAS", "SET_CC", "SET_RZ"):
            table = {"SET_BIAS": self.topo.bias, "SET_CC": self.topo.caps, "SET_RZ": self.topo.res}[v]
            p, unit = table[a[0]]
            val = float(a[1])
            lo, hi = (0.0, float(self.cond["VDD"])) if unit == "V" else BOUNDS[unit]
            if not (lo <= val <= hi):
                return None, "%s %s: %g %s outside %g..%g" % (v, a[0], val, unit, lo, hi)
            if unit in COUNT_UNITS:
                if val != int(val):
                    return None, "%s %s: the %s count must be an integer" % (v, a[0], unit)
                P[p] = int(val)
            else:
                P[p] = val
            return d, None
        if v == "MATCH":
            da, db = self.topo.devices[a[0]], self.topo.devices[a[1]]
            if da.name == db.name:
                return None, "devA and devB are the same device"
            if da.type != db.type:
                return None, "%s is %s, %s is %s" % (da.name, da.type, db.name, db.type)
            P[db.W], P[db.L], P[db.M] = P[da.W], P[da.L], P[da.M]
            return d, None
        return None, "unknown verb %s" % v

    # ------------------------------------------------------------- netlists
    def _param_lines(self, d: dict) -> str:
        lines = [".param %s=%s" % (k, repr(to_si(self.units[k], v)))
                 for k, v in sorted(d["params"].items())]
        for k, e in self.topo.exprs.items():
            lines.append(".param %s=%s" % (k, e))
        return "\n".join(lines)

    def _header(self, d: dict) -> str:
        ng = os.path.join(pdk_root(), "sky130A", "libs.tech", "ngspice")
        reduced = os.path.join(ng, "dopt_tt.lib.spice")      # trim_models.py
        if os.path.exists(reduced) and not os.environ.get("DOPT_T1_FULL_LIB"):
            models = '.include "%s"' % reduced
        else:
            models = '.lib "%s" tt' % os.path.join(ng, "sky130.lib.spice")
        return "\n".join(["* dopt T1 testbench", models, '.include "dut.spice"',
                          self._param_lines(d), ".temp %g" % self.cond.get("TEMP", 27),
                          ".options gmin=1e-12"])

    def _op_prints(self, inst: str) -> Tuple[str, List[Tuple[str, str, str]]]:
        lines, keys = [], []
        q = ("id", "vgs", "vds", "vth", "vdsat", "gm", "gds")
        k = 0
        for dn, dev in self.topo.devices.items():
            for (iname, dd, g, s, b, model, mult) in dev.instances:
                mname = "m" + model
                for qq in q:
                    v = "o%d_%s" % (k, qq)
                    lines.append("let %s = @m.%s.%s.%s[%s]" % (v, inst, iname.lower(), mname, qq))
                    lines.append("print %s" % v)
                keys.append((dn, iname, dev.type))
                k += 1
        return "\n".join(lines), keys

    def _amp_tb(self, d: dict) -> Tuple[str, List]:
        c = self.cond
        sub = self.topo.subckt
        ops, keys = self._op_prints("xop1")
        tb = "\n".join([
            self._header(d),
            ".param supply_voltage=%g VCM=%g PARAM_CLOAD=%g" % (c["VDD"], c["VCM"], c["CLOAD"]),
            "V1 vdd 0 'supply_voltage'", "V2 vss 0 0", "Vindc opin 0 'VCM'",
            "Vin signal_in 0 dc 'VCM' ac 1",
            "Lfb opout opout_dc 1T", "Cin opout_dc signal_in 1T",
            "Xop1 vss vdd opout_dc opin opout %s" % sub, "Cload1 opout 0 'PARAM_CLOAD'",
            "VVDDApsrr vddpsrr 0 'supply_voltage' AC=1",
            "xop3 vss vddpsrr ppsr1 opin ppsr1 %s" % sub, "Cload3 ppsr1 0 'PARAM_CLOAD'",
            "VVDDdc vdddc 0 'supply_voltage'",
            "xop5 vss vdddc vout6 opin vout6 %s" % sub, "Cload5 vout6 0 'PARAM_CLOAD'",
            ".control", "set wr_singlescale", "option numdgt=7", "op",
            "let q_idd = -i(vvdddc)", "print q_idd", "let q_vbuf = v(vout6)", "print q_vbuf",
            "let q_vol = v(opout)", "print q_vol",
            ops,
            "ac dec 20 1e-4 1e9", "wrdata ac.txt vdb(opout) vp(opout) vdb(ppsr1)",
            "quit", ".endc", ".end"])
        return tb, keys

    def _ldo_inst(self, k: int, vdd: str, inp: str, out: str, fb: str) -> List[str]:
        n = self.topo.name
        if n == "ldo_simple":
            return ["x%d %s %s vref_in vb_%d 0 %s ldo_simple" % (k, vdd, inp, k, out),
                    "Vbs%d vb_%d 0 'Vb'" % (k, k)]
        if n == "ldo_folded_cascode":
            return ["x%d %s %s vb2_%d vref_in vb1_%d 0 %s ldo_folded_cascode" % (k, vdd, inp, k, k, out),
                    "Vb1s%d vb1_%d 0 'Vb1'" % (k, k), "Vb2s%d vb2_%d 0 'Vb2'" % (k, k)]
        return ["x%d 0 %s vref_in %s %s %s ib_%d %s" % (k, vdd, out, fb, inp, k, n),
                "Ibs%d vdd ib_%d DC='current_0_bias'" % (k, k)]

    def _ldo_tb(self, d: dict) -> Tuple[str, List]:
        c = self.cond
        unity = self.topo.name in ("ldo_simple", "ldo_folded_cascode")
        cl = "sky130_fd_pr__cap_mim_m3_1 W=30 L=30 MF=M_CL m=M_CL"
        lines = [self._header(d),
                 ".param supply_voltage=%g Vref=%g" % (c["VDD"], c["VREF"]),
                 "V1 vdd 0 'supply_voltage'", "Vindc vref_in 0 'Vref'",
                 "Vin signal_in 0 dc 'Vref' ac 1"]
        if unity:
            lines += self._ldo_inst(1, "vdd", "vinp1", "vreg1", "vreg1") + ["Lfb vinp1 vreg1 1T"]
            fb1, out2, out3 = "vreg1", "vreg2", "vreg3"
            lines += self._ldo_inst(2, "vddpsrr", "vreg2", "vreg2", "vreg2")
            lines += self._ldo_inst(3, "vdddc", "vreg3", "vreg3", "vreg3")
        else:
            lines += self._ldo_inst(1, "vdd", "vinp1", "vreg1", "vfb1") + ["Lfb vinp1 vfb1 1T"]
            fb1, out2, out3 = "vfb1", "vreg2", "vreg3"
            lines += self._ldo_inst(2, "vddpsrr", "vfb2", "vreg2", "vfb2")
            lines += self._ldo_inst(3, "vdddc", "vfb3", "vreg3", "vfb3")
        lines += ["Cfb vinp1 signal_in 1T",
                  "VVDDApsrr vddpsrr 0 'supply_voltage' AC=1", "VVDDdc vdddc 0 'supply_voltage'"]
        for k, o in ((1, "vreg1"), (2, "vreg2"), (3, "vreg3")):
            lines += ["XCL%d %s 0 %s" % (k, o, cl), "Iload%d %s 0 %g" % (k, o, c["IMAX"])]
        if self.topo.name == "ldo_folded_cascode":
            lines += [".nodeset v(vreg1)=%g v(vreg2)=%g v(vreg3)=%g" % ((c["VREF"],) * 3)]
        ops, keys = self._op_prints("x1")
        dv = (c["VHI"] - c["VLO"]) / 8.0
        di = (c["IMAX"] - c["IMIN"]) / 10.0
        lines += [".control", "set wr_singlescale", "option numdgt=7",
                  "alter iload3 dc=%g" % c["IMIN"], "op",
                  "let q_idd = -i(vvdddc)", "print q_idd", "let q_vmin = v(%s)" % out3, "print q_vmin",
                  "alter iload3 dc=%g" % c["IMAX"], "op", "let q_vmax = v(%s)" % out3, "print q_vmax",
                  "dc vvdddc %g %g %g" % (c["VLO"], c["VHI"], dv), "wrdata line.txt v(%s)" % out3,
                  "dc iload3 %g %g %g" % (c["IMIN"], c["IMAX"], di), "wrdata load.txt v(%s)" % out3,
                  "alter iload1 dc=%g" % c["IMAX"], "alter iload2 dc=%g" % c["IMAX"],
                  "ac dec 20 1e-4 1e9", "wrdata acmax.txt vdb(%s) vp(%s) vdb(%s)" % (fb1, fb1, out2),
                  "alter iload1 dc=%g" % c["IMIN"], "alter iload2 dc=%g" % c["IMIN"],
                  "ac dec 20 1e-4 1e9", "wrdata acmin.txt vdb(%s) vp(%s)" % (fb1, fb1),
                  "alter iload1 dc=%g" % c["IMAX"], "op", ops,
                  "quit", ".endc", ".end"]
        return "\n".join(lines), keys

    # ----------------------------------------------------------------- solve
    def _run(self, d: dict):
        tmp = tempfile.mkdtemp(prefix="ng_")
        try:
            with open(os.path.join(tmp, "dut.spice"), "w") as fh:
                fh.write(self.topo.netlist)
            with open(os.path.join(tmp, ".spiceinit"), "w") as fh:
                fh.write("set ngbehavior=hsa\nset ng_nomodcheck\nset skywaterpdk\nset num_threads=1\n")
            tb, keys = (self._amp_tb(d) if self.topo.kind == "amp" else self._ldo_tb(d))
            with open(os.path.join(tmp, "tb.cir"), "w") as fh:
                fh.write(tb)
            p = subprocess.run([ngspice_path(), "-b", "tb.cir"], cwd=tmp, capture_output=True,
                               text=True, timeout=180)
            vals = {}
            for m in re.finditer(r"^\s*([a-z][a-z0-9_]*)\s*=\s*([-+0-9.eE]+)\s*$", p.stdout, re.MULTILINE):
                vals[m.group(1)] = float(m.group(2))
            files = {n: _read_wrdata(os.path.join(tmp, n + ".txt"))
                     for n in ("ac", "acmax", "acmin", "line", "load")}
            errs = [l for l in (p.stdout + "\n" + p.stderr).splitlines()
                    if re.search(r"error|failed|singular|timestep too small", l, re.IGNORECASE)]
            return vals, files, keys, errs
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _op_table(self, vals, keys):
        rows = []
        for k, (dn, inst, typ) in enumerate(keys):
            g = lambda q: vals.get("o%d_%s" % (k, q))
            idv, vgs, vds, vth, vdsat = g("id"), g("vgs"), g("vds"), g("vth"), g("vdsat")
            region = None
            if None not in (vgs, vds, vth, vdsat):
                if abs(vgs) < abs(vth):
                    region = "sub-vt"
                elif abs(vds) >= abs(vdsat):
                    region = "sat"
                else:
                    region = "triode"
            rows.append([dn, inst, typ, idv, vgs, vds, vth, vdsat, g("gm"), g("gds"), region])
        return rows

    def _solve(self, d: dict) -> Result:
        vals, files, keys, errs = self._run(d)
        if self.topo.kind == "amp":
            return self._amp_result(d, vals, files, keys, errs)
        return self._ldo_result(d, vals, files, keys, errs)

    def _amp_result(self, d, vals, files, keys, errs) -> Result:
        sp, c = self.sp, self.cond
        ac = files.get("ac")
        cons_spec = sp["constraints"]
        native = {"kind": "amp", "cond": c, "op": self._op_table(vals, keys), "errors": errs[:5]}
        if ac is None or "q_idd" not in vals or ac.shape[1] < 4:
            return self.failure_result("ngspice: no operating point / AC result (%s)" % (
                errs[0].strip() if errs else "no output"), None, native)
        f, db, ph, dbp = ac[:, 0], ac[:, 1], np.degrees(ac[:, 2]), ac[:, 3]
        gain = float(db[0])
        ugf, pm = ugf_pm(f, db, ph)
        power_uw = float(vals["q_idd"] * c["VDD"] * 1e6)
        psrr = float(-dbp[0])
        dec = [1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9]
        native.update({"gain_db": gain, "ugf_hz": ugf, "pm_deg": pm, "psrr_db": psrr,
                       "idd_a": vals["q_idd"], "power_uw": power_uw,
                       "vos_mv": (vals.get("q_vbuf", float("nan")) - c["VCM"]) * 1e3,
                       "vout_ol": vals.get("q_vol"),
                       "bode": [[x, float(np.interp(np.log10(x), np.log10(f), db)),
                                 float(np.interp(np.log10(x), np.log10(f), np.degrees(np.unwrap(np.radians(ph)))))]
                                for x in dec]})
        val = {"gain_dB": gain, "UGF_MHz": None if ugf is None else ugf / 1e6, "PM_deg": pm}
        cons = [constraint(k["name"], k["op"], val[k["name"]], k["limit"], k.get("units", ""))
                for k in cons_spec]
        return Result(power_uw, cons, all(x.satisfied for x in cons), {"native": native}, None, 0.0)

    def _ldo_result(self, d, vals, files, keys, errs) -> Result:
        sp, c = self.sp, self.cond
        native = {"kind": "ldo", "cond": c, "op": self._op_table(vals, keys), "errors": errs[:5]}
        need = ("acmax", "acmin", "line", "load")
        if any(files.get(n) is None for n in need) or "q_idd" not in vals:
            return self.failure_result("ngspice: missing analysis output (%s)" % (
                errs[0].strip() if errs else "no output"), None, native)
        amax, amin = files["acmax"], files["acmin"]
        g_max, ugf_max, pm_max = float(amax[0, 1]), *ugf_pm(amax[:, 0], amax[:, 1], np.degrees(amax[:, 2]))
        g_min, ugf_min, pm_min = float(amin[0, 1]), *ugf_pm(amin[:, 0], amin[:, 1], np.degrees(amin[:, 2]))
        psrr = float(-np.interp(3.0, np.log10(amax[:, 0]), amax[:, 3]))
        ln, lo = files["line"], files["load"]
        line_reg = float((ln[-1, 1] - ln[0, 1]) / (ln[-1, 0] - ln[0, 0]) * 1e3)           # mV/V
        load_reg = float((lo[0, 1] - lo[-1, 1]) / ((lo[-1, 0] - lo[0, 0]) * 1e3) * 1e3)  # mV/mA
        iq_ua = float((vals["q_idd"] - c["IMIN"]) * 1e6)
        vnom = vals.get("q_vmax")
        verr = None if vnom is None else abs(vnom - float(sp["vout_target"])) * 1e3
        native.update({"loop_gain_db_max": g_max, "ugf_max_hz": ugf_max, "pm_max_deg": pm_max,
                       "loop_gain_db_min": g_min, "ugf_min_hz": ugf_min, "pm_min_deg": pm_min,
                       "psrr_1k_db": psrr, "line_reg_mv_per_v": line_reg, "load_reg_mv_per_ma": load_reg,
                       "iq_ua": iq_ua, "vout_minload": vals.get("q_vmin"), "vout_maxload": vnom,
                       "vout_target": sp["vout_target"]})
        val = {"loop_gain_dB": min(g_max, g_min), "PM_maxload_deg": pm_max, "PM_minload_deg": pm_min,
               "PSRR_1kHz_dB": psrr, "line_reg_mV_per_V": abs(line_reg),
               "load_reg_mV_per_mA": abs(load_reg), "Vout_error_mV": verr}
        cons = [constraint(k["name"], k["op"], val[k["name"]], k["limit"], k.get("units", ""))
                for k in sp["constraints"]]
        return Result(iq_ua, cons, all(x.satisfied for x in cons), {"native": native}, None, 0.0)

    def rescore(self, res: Result) -> Result:
        """Constraints and feasibility of an existing reading under the
        current spec (no solver call; used by the generator only)."""
        n = res.diagnostics.get("native") or {}
        if res.failure or not n:
            return res
        if n.get("kind") == "amp":
            val = {"gain_dB": n["gain_db"], "UGF_MHz": None if n["ugf_hz"] is None else n["ugf_hz"] / 1e6,
                   "PM_deg": n["pm_deg"]}
        else:
            vt = float(self.sp["vout_target"])
            n["vout_target"] = vt
            val = {"loop_gain_dB": min(n["loop_gain_db_max"], n["loop_gain_db_min"]),
                   "PM_maxload_deg": n["pm_max_deg"], "PM_minload_deg": n["pm_min_deg"],
                   "PSRR_1kHz_dB": n["psrr_1k_db"], "line_reg_mV_per_V": abs(n["line_reg_mv_per_v"]),
                   "load_reg_mV_per_mA": abs(n["load_reg_mv_per_ma"]),
                   "Vout_error_mV": None if n.get("vout_maxload") is None else abs(n["vout_maxload"] - vt) * 1e3}
        res.constraints = [constraint(k["name"], k["op"], val[k["name"]], k["limit"], k.get("units", ""))
                           for k in self.sp["constraints"]]
        res.feasible = all(x.satisfied for x in res.constraints)
        return res

    # ---------------------------------------------------------------- render
    def render(self, res: Result) -> str:
        n = res.diagnostics.get("native") or {}
        c = n.get("cond", self.cond)
        out = ["NGSPICE %s  SkyWater sky130 tt  T = %g C" % (ngspice_version(), c.get("TEMP", 27))]
        if n.get("kind") == "amp" or self.topo.kind == "amp":
            out[0] += "  VDD %g V  VCM %g V  CL %s pF" % (c["VDD"], c["VCM"], _f(c["CLOAD"] * 1e12))
        else:
            out[0] += "  VDD %g V  Vref %g V  load %s..%s mA" % (c["VDD"], c["VREF"], _f(c["IMIN"] * 1e3),
                                                                 _f(c["IMAX"] * 1e3))
        if n.get("op"):
            out.append("OPERATING POINT (%s instance%s)" % (
                "open-loop" if self.topo.kind == "amp" else "regulator", "" if self.topo.kind == "amp"
                else ", maximum load"))
            out.append("group      inst   type  id[uA]    vgs[V]   vds[V]   vth[V]   vdsat[V] gm[uS]    gds[uS]   region")
            for (dn, inst, typ, idv, vgs, vds, vth, vds_, gm, gds, reg) in n["op"]:
                sc = lambda v, s=1.0: _f(None if v is None else v * s)
                out.append("%-10s %-6s %-5s %-9s %-8s %-8s %-8s %-8s %-9s %-9s %s" % (
                    dn, inst.lower(), typ, sc(idv, 1e6), sc(vgs), sc(vds), sc(vth), sc(vds_),
                    sc(gm, 1e6), sc(gds, 1e6), reg or "-"))
        if res.failure:
            out.append("SIMULATION FAILED: %s" % res.failure)
            out.append("FEASIBLE: no")
            return "\n".join(out)
        if n.get("kind") == "amp":
            out.append("AC (open loop): DC gain %s dB; unity-gain frequency %s; phase margin %s deg" % (
                _f(n["gain_db"]), ("%s MHz" % _f(n["ugf_hz"] / 1e6)) if n["ugf_hz"] else "none (gain never crosses 0 dB)",
                _f(n["pm_deg"])))
            out.append("Bode  f[Hz]:  " + " ".join("%8.3g" % r[0] for r in n["bode"]))
            out.append("      gain dB:" + " ".join("%8s" % _f(r[1], 4) for r in n["bode"]))
            out.append("      phase:  " + " ".join("%8s" % _f(r[2], 4) for r in n["bode"]))
            out.append("Unity-gain buffer: supply current %s uA, power %s uW, output %s V (offset %s mV); "
                       "PSRR+ (DC) %s dB" % (_f(n["idd_a"] * 1e6), _f(n["power_uw"]),
                                             _f(n["vos_mv"] / 1e3 + c["VCM"], 6), _f(n["vos_mv"]), _f(n["psrr_db"])))
        else:
            out.append("LOOP (max load): DC gain %s dB, unity-gain %s, PM %s deg" % (
                _f(n["loop_gain_db_max"]), ("%s kHz" % _f(n["ugf_max_hz"] / 1e3)) if n["ugf_max_hz"] else "none",
                _f(n["pm_max_deg"])))
            out.append("LOOP (min load): DC gain %s dB, unity-gain %s, PM %s deg" % (
                _f(n["loop_gain_db_min"]), ("%s kHz" % _f(n["ugf_min_hz"] / 1e3)) if n["ugf_min_hz"] else "none",
                _f(n["pm_min_deg"])))
            out.append("Output %s V at min load, %s V at max load (target %s V); line regulation %s mV/V; "
                       "load regulation %s mV/mA; PSRR at 1 kHz %s dB" % (
                           _f(n["vout_minload"], 6), _f(n["vout_maxload"], 6), _f(n["vout_target"], 5),
                           _f(n["line_reg_mv_per_v"]), _f(n["load_reg_mv_per_ma"]), _f(n["psrr_1k_db"])))
            out.append("Quiescent current (min load) %s uA" % _f(n["iq_ua"]))
        ob = self.problem.get("objective", {})
        out.append("OBJECTIVE %s = %s %s (minimise)" % (ob.get("name", "objective"), _f(res.objective),
                                                       ob.get("units", "")))
        for k in res.constraints:
            out.append("%-20s %s %s : %s %s (margin %+.4f)" % (k.name, k.op, _f(k.limit), _f(k.value),
                                                               "ok" if k.satisfied else "VIOLATED", k.margin))
        out.append("FEASIBLE: %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def _fmt_param(self, p: str, v: float) -> str:
        for table in (self.topo.bias, self.topo.caps, self.topo.res):
            for n, (pp, unit) in table.items():
                if pp == p:
                    return "%s %.6g %s" % (n, v, unit)
        return "%s %.6g" % (p, v)

    def describe(self, d: dict) -> str:
        P = d["params"]
        out = ["DESIGN (W, L in um; m = multiplier)"]
        for n in self.free_devices():
            dv = self.topo.devices[n]
            out.append("%-10s %s W %.6g L %.6g m %d" % (n, dv.type, P[dv.W], P[dv.L], int(P[dv.M])))
        rest = [self._fmt_param(p, P[p]) for t in (self.topo.bias, self.topo.caps, self.topo.res)
                for (p, _u) in t.values()]
        if rest:
            out.append("; ".join(rest))
        return "\n".join(out)

    # ------------------------------------------------------- comparator helpers
    def legal_edits(self, d: dict, rng=None) -> List[Edit]:
        P, out = d["params"], []
        for n in self.free_devices():
            dv = self.topo.devices[n]
            for f in (0.8, 1.25):
                w = float("%.4g" % (P[dv.W] * f))
                if BOUNDS["W"][0] <= w <= BOUNDS["W"][1] and w != P[dv.W]:
                    out.append(Edit("SET_W", (n, w)))
                l_ = float("%.4g" % (P[dv.L] * f))
                if BOUNDS["L"][0] <= l_ <= BOUNDS["L"][1] and l_ != P[dv.L]:
                    out.append(Edit("SET_L", (n, l_)))
            for m in (P[dv.M] - 1, P[dv.M] + 1, int(round(P[dv.M] * 1.25))):
                if BOUNDS["M"][0] <= m <= BOUNDS["M"][1] and m != P[dv.M]:
                    out.append(Edit("SET_M", (n, int(m))))
        for verb, table in (("SET_BIAS", self.topo.bias), ("SET_CC", self.topo.caps), ("SET_RZ", self.topo.res)):
            for n, (p, u) in table.items():
                if u == "V":
                    cands = [round(P[p] - 0.02, 4), round(P[p] + 0.02, 4)]
                elif u in COUNT_UNITS:
                    cands = [P[p] - max(1, int(0.2 * P[p])), P[p] + max(1, int(0.25 * P[p]))]
                else:
                    cands = [float("%.4g" % (P[p] * 0.8)), float("%.4g" % (P[p] * 1.25))]
                for c in cands:
                    out.append(Edit(verb, (n, c)))
        # ordered MATCH pairs of distinct same-type devices that change the design
        devs = self.free_devices()
        out += [Edit("MATCH", (a, b)) for a in devs for b in devs if a != b]
        k0, res = self.key(d), []
        for e in out:
            nd = self.apply(d, e)[0]
            if nd is None or (e.verb == "MATCH" and self.key(nd) == k0):
                continue
            res.append(e)
        return res

    def _vec_params(self) -> List[str]:
        return sorted(self.topo.defaults)

    def vector_space(self, d: dict) -> VectorSpace:
        names, lo, hi, kinds, log = [], [], [], [], []
        for p in self._vec_params():
            u = self.units[p]
            if u == "V":
                a, b = 0.0, float(self.cond["VDD"])
            else:
                a, b = BOUNDS[u]
            names.append(p); lo.append(float(a)); hi.append(float(b))
            kinds.append("int" if u in COUNT_UNITS else "cont")
            log.append(u != "V")
        return VectorSpace(names, lo, hi, kinds, log)

    def to_vector(self, d: dict) -> List[float]:
        return [float(d["params"][p]) for p in self._vec_params()]

    def from_vector(self, x: Sequence[float], template: dict) -> dict:
        d = copy.deepcopy(template)
        for p, v in zip(self._vec_params(), x):
            d["params"][p] = _clip_param(self, p, float(v))
        return d

    def brief(self) -> str:
        sp, c, tp = self.sp, self.cond, self.topo
        out = ["DESIGN BRIEF: size the %s %s (AnalogGym topology %s) in SkyWater sky130 (1.8 V devices), "
               "corner tt, %g C." % (
                   "two/three-stage operational amplifier" if tp.kind == "amp" else "low-dropout regulator",
                   tp.subckt, tp.name, c.get("TEMP", 27))]
        out.append("NETLIST (subcircuit; sizes are the design parameters):")
        out += [l for l in tp.netlist.splitlines() if l.strip()]
        out.append("DEVICE GROUPS (one W, L, m per group; instance multiplier shown):")
        for n, dv in tp.devices.items():
            if dv.tied_to:
                out.append("  %s: sized with %s (matched by the topology)" % (n, dv.tied_to))
                continue
            out.append("  %s (%s): %s" % (n, dv.type, ", ".join(
                "%s d=%s g=%s s=%s m=%s" % (i[0], i[1], i[2], i[3], i[6]) for i in dv.instances)))
        if tp.bias:
            out.append("BIAS SOURCES: " + "; ".join("%s (%s)" % (n, u) for n, (p, u) in tp.bias.items()))
        if tp.caps:
            out.append("CAPACITORS: " + "; ".join("%s (%s)" % (n, {"pF": "pF", "MIM10": "count of 10x10 um MIM units",
                                                                    "MIM30": "count of 30x30 um MIM units"}[u])
                                                  for n, (p, u) in tp.caps.items()))
        if tp.res:
            out.append("RESISTORS: " + "; ".join("%s (%s)" % (n, "kohm" if u == "kohm" else
                                                              "parallel count of high-po poly units")
                                                 for n, (p, u) in tp.res.items()))
        out.append("Limits: W %g..%g um, L %g..%g um, m %d..%d." % (*BOUNDS["W"], *BOUNDS["L"], *BOUNDS["M"]))
        if tp.kind == "amp":
            out.append("TESTBENCH: VDD %g V, input common mode %g V, load %s pF. Open-loop response from a "
                       "1 TH / 1 TF loop break (inverting input); supply current from a unity-gain buffer "
                       "copy." % (c["VDD"], c["VCM"], _f(c["CLOAD"] * 1e12)))
            out.append("OBJECTIVE: minimise supply power (uW) of the amplifier.")
        else:
            out.append("TESTBENCH: VDD %g V, reference %g V, load %s mA to %s mA, output target %s V; "
                       "loop response from a 1 TH / 1 TF break at the feedback input; line regulation over "
                       "VDD %g..%g V at max load; load regulation over the load range." % (
                           c["VDD"], c["VREF"], _f(c["IMIN"] * 1e3), _f(c["IMAX"] * 1e3), _f(sp["vout_target"], 5),
                           c["VLO"], c["VHI"]))
            out.append("OBJECTIVE: minimise quiescent current (uA) at minimum load.")
        out.append("REQUIREMENTS: " + "; ".join("%s %s %s" % (k["name"], k["op"], _f(k["limit"]))
                                                for k in sp["constraints"]) + ".")
        out.append("Solver: ngspice %s, transistor models sky130_fd_pr (BSIM4)." % ngspice_version())
        return "\n".join(out)

    # ------------------------------------------------------------ witnesses
    def improve(self, d: dict, evals: int = 360) -> dict:          # 3x the v1-v3 120 calls
        """Better witness: coordinate search on every design parameter (x0.8 /
        x1.25, integers +-1 or x0.8/x1.25), keeping feasible objective gains."""
        r = self.solve(d)
        if not r.feasible:
            return d
        cur, best = copy.deepcopy(d), r.objective
        used = 0
        factors = (0.8, 1.25)
        keys = sorted(cur["params"])
        while used < evals:
            gained = False
            for p in keys:
                for fct in factors:
                    e = copy.deepcopy(cur)
                    v = e["params"][p]
                    nv = v * fct
                    if isinstance(v, int):
                        nv = max(1, int(round(nv)) if int(round(nv)) != v else v + (1 if fct > 1 else -1))
                    e["params"][p] = _clip_param(self, p, nv)
                    if e["params"][p] == v:
                        continue
                    rr = self.solve(e)
                    used += 1
                    if rr.feasible and rr.objective < best - 1e-9:
                        cur, best, gained = e, rr.objective, True
                        break
                    if used >= evals:
                        break
                if used >= evals:
                    break
            if not gained:
                break
        return cur


def _unit_of(env: AnalogEnv, p: str) -> str:
    return env.units.get(p) or _unit_of_topo(env.topo, p)


def _clip_param(env: AnalogEnv, p: str, v: float):
    """Generator / reference-optimizer helper (never used by apply)."""
    u = _unit_of(env, p)
    if u == "V":
        return round(min(max(v, 0.0), float(env.cond["VDD"])), 4)
    lo, hi = BOUNDS[u]
    if u in COUNT_UNITS:
        return int(min(max(int(round(v)), lo), hi))
    return float("%.4g" % min(max(v, lo), hi))


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------

TOPOLOGIES = []
for _i in range(max(len(T.AMP_ORDER), len(T.LDO_ORDER))):
    if _i < len(T.AMP_ORDER):
        TOPOLOGIES.append(T.AMP_ORDER[_i])
    if _i % 4 == 0 and _i // 4 < len(T.LDO_ORDER):
        TOPOLOGIES.append(T.LDO_ORDER[_i // 4])


def _perturb(env: AnalogEnv, d: dict, rng, sigma: float) -> dict:
    e = copy.deepcopy(d)
    for p, v in e["params"].items():
        u = _unit_of(env, p)
        s = sigma * (0.5 if u in ("L", "V") else 1.0)
        nv = v * math.exp(rng.uniform(-s, s)) if u != "V" else v + rng.uniform(-0.15, 0.15)
        e["params"][p] = _clip_param(env, p, nv)
    return e


PM_QUALIFY = {"amp": 45.0, "ldo": 30.0}


def make_problem(index: int, split: str = "train", base_seed: int = 20261202,
                 witnesses: bool = True, n_samples: int = 40, start: Optional[str] = None) -> dict:
    """Topology TOPOLOGIES[index]; if no sampled sizing of it reaches a stable
    reference (PM >= 45 deg amp / 30 deg LDO), the next topology is used.
    start: None allocates the start kind by index parity; "repair" / "headroom" forces it
    (LDO topologies sit at fixed parities of the topology cycle)."""
    seed = seed_for(FAMILY, index, base_seed)
    last = None
    for k in range(len(TOPOLOGIES)):
        name = TOPOLOGIES[(index + k) % len(TOPOLOGIES)]
        try:
            return _make(name, index, seed + k, np.random.default_rng(seed + k), split, witnesses,
                         n_samples, start)
        except RuntimeError as e:
            last = e
    raise last


def _make(name: str, index: int, seed: int, rng, split: str, witnesses: bool, n_samples: int,
          start_kind: Optional[str] = None) -> dict:
    topo = T.load(name)
    cond = dict(topo.conditions)
    cond["TEMP"] = 27.0
    if topo.kind == "amp":
        cond["VDD"] = 1.8
        cond["CLOAD"] = float("%.3g" % (topo.conditions["CLOAD"] * rng.uniform(0.5, 2.0)))
        cond["VCM"] = float(topo.conditions["VCM"])
        objective = {"name": "power", "units": "uW", "direction": "min"}
    else:
        cond["IMAX"] = float("%.3g" % (cond["IMAX"] * rng.uniform(0.5, 1.0)))
        objective = {"name": "Iq", "units": "uA", "direction": "min"}
    pid = "T1_%s_%04d" % (name, index)
    spec = {"topology": name, "conditions": cond, "constraints": [], "vout_target": cond.get("VREF", 0.0)}
    env = AnalogEnv()
    env.load(static_problem(pid, FAMILY, spec, {"name": "ngspice"}, objective, []))
    d_def = env.default_design()
    # ---- sample designs around the AnalogGym sizing; measure each. A second
    # round enlarges the compensation / output capacitors (x2..x10) when the
    # first finds no stable sizing.
    def pm_of(n):
        return n["pm_deg"] if topo.kind == "amp" else min(n["pm_max_deg"], n["pm_min_deg"])

    meas, results = [], {}
    for rnd in range(2):
        if rnd == 0:
            pool = [d_def] + [_perturb(env, d_def, rng, math.log(3.0)) for _ in range(n_samples)]
        else:
            pool = []
            for _ in range(n_samples):
                e = _perturb(env, d_def, rng, math.log(2.0))
                for _n, (p, _u) in topo.caps.items():
                    e["params"][p] = _clip_param(env, p, e["params"][p] * rng.uniform(2.0, 10.0))
                pool.append(e)
        for d in pool:
            r = env.solve(d)
            if r.failure:
                continue
            n = r.diagnostics.get("native") or {}
            if topo.kind == "amp":
                if n.get("ugf_hz") is None or n.get("pm_deg") is None:
                    continue
            elif None in (n.get("pm_max_deg"), n.get("pm_min_deg")):
                continue
            meas.append((d, n))
            results[id(d)] = r
        if any(pm_of(m[1]) >= PM_QUALIFY[topo.kind] for m in meas):
            break
    if not any(pm_of(m[1]) >= PM_QUALIFY[topo.kind] for m in meas):
        raise RuntimeError("T1 %s: no sampled sizing is stable (PM >= %g deg)" % (name, PM_QUALIFY[topo.kind]))
    def _nz(x):
        # a floored '>=' limit of exactly 0 has no relative margin in the harness; -1 stays
        # inside the reference's performance
        return -1.0 if x == 0 else x

    if topo.kind == "amp":
        ok = [m for m in meas if m[1]["pm_deg"] >= PM_QUALIFY["amp"]]
        ref_d, ref = max(ok, key=lambda m: m[1]["gain_db"] + 20 * math.log10(m[1]["ugf_hz"])
                         - 10 * math.log10(max(m[1]["power_uw"], 1e-3)))
        cons = [{"name": "gain_dB", "op": ">=", "limit": _nz(float(math.floor(ref["gain_db"] - rng.uniform(0.5, 4)))), "units": "dB"},
                {"name": "UGF_MHz", "op": ">=", "limit": float("%.3g" % (ref["ugf_hz"] / 1e6 * rng.uniform(0.6, 0.95))), "units": "MHz"},
                {"name": "PM_deg", "op": ">=", "limit": float(math.floor(min(60.0, ref["pm_deg"] - rng.uniform(0.5, 3)))), "units": "deg"}]
    else:
        ok = [m for m in meas if min(m[1]["pm_max_deg"], m[1]["pm_min_deg"]) >= PM_QUALIFY["ldo"]]
        ref_d, ref = max(ok, key=lambda m: min(m[1]["loop_gain_db_max"], m[1]["loop_gain_db_min"])
                         - 5 * math.log10(max(m[1]["iq_ua"], 1e-3)))
        spec["vout_target"] = float(round(ref["vout_maxload"], 3))
        pm_ref = min(ref["pm_max_deg"], ref["pm_min_deg"])
        cons = [{"name": "loop_gain_dB", "op": ">=", "limit": _nz(float(math.floor(min(ref["loop_gain_db_max"], ref["loop_gain_db_min"]) - rng.uniform(0.5, 4)))), "units": "dB"},
                {"name": "PM_maxload_deg", "op": ">=", "limit": float(math.floor(min(45.0, pm_ref - rng.uniform(0.5, 3)))), "units": "deg"},
                {"name": "PM_minload_deg", "op": ">=", "limit": float(math.floor(min(45.0, pm_ref - rng.uniform(0.5, 3)))), "units": "deg"},
                {"name": "PSRR_1kHz_dB", "op": ">=", "limit": _nz(float(math.floor(ref["psrr_1k_db"] - rng.uniform(1, 6)))), "units": "dB"},
                {"name": "line_reg_mV_per_V", "op": "<=", "limit": float("%.3g" % (abs(ref["line_reg_mv_per_v"]) * rng.uniform(1.2, 2.0) + 0.05)), "units": "mV/V"},
                {"name": "load_reg_mV_per_mA", "op": "<=", "limit": float("%.3g" % (abs(ref["load_reg_mv_per_ma"]) * rng.uniform(1.2, 2.0) + 0.005)), "units": "mV/mA"},
                {"name": "Vout_error_mV", "op": "<=", "limit": 20.0, "units": "mV"}]
    spec["constraints"] = cons
    env.load(static_problem(pid, FAMILY, spec, {"name": "ngspice"}, objective, cons))
    r_ref = env.rescore(results[id(ref_d)])
    if not r_ref.feasible:
        raise RuntimeError("T1 %s: reference design not feasible under its own spec" % name)
    # ---- start design (mix allocated by index parity): repairable infeasible
    # sample, or a feasible over-biased sizing with headroom
    rng.random()
    start = start_kind or ("headroom" if index % 2 else "repair")
    scored = []
    for d, _n in meas:
        if d is ref_d:
            continue
        rr = env.rescore(results[id(d)])
        nviol = sum(1 for k in rr.constraints if not k.satisfied)
        scored.append((d, rr, nviol))
    design0 = None
    if start == "repair":
        cands = [s for s in scored if 1 <= s[2] <= 2] or [s for s in scored if s[2] >= 1]
        if cands:
            design0 = cands[int(rng.integers(len(cands)))][0]
    else:
        cands = [s for s in scored if s[2] == 0 and s[1].objective > r_ref.objective]
        if cands:
            design0 = cands[int(rng.integers(len(cands)))][0]
        else:
            # the reference over-biased: bias currents x1.3-1.8 (tail-gate bias
            # voltages Vb / Vb1 +30..80 mV); kept only if still feasible
            for fct in (float(rng.uniform(1.3, 1.8)), 1.15):
                e = copy.deepcopy(ref_d)
                for bn, (p, u) in topo.bias.items():
                    if u == "uA":
                        e["params"][p] = _clip_param(env, p, e["params"][p] * fct)
                    elif bn in ("Vb", "Vb1"):
                        e["params"][p] = _clip_param(env, p, e["params"][p] + 0.1 * (fct - 1.0))
                if env.key(e) == env.key(ref_d):
                    continue
                re_ = env.solve(e)
                if re_.feasible and re_.objective > r_ref.objective:
                    design0 = e
                    break
    if design0 is None:
        start = "repair" if start == "headroom" else "headroom"
        if start == "repair":
            cands = [s for s in scored if s[2] >= 1]
        else:
            cands = [s for s in scored if s[2] == 0]
        design0 = cands[0][0] if cands else ref_d
        if design0 is ref_d:
            start = "reference"
    wit = {}
    if witnesses:
        better = env.improve(ref_d)
        rb = env.solve(better)
        if not (rb.feasible and rb.objective < r_ref.objective):
            # better must be strictly better (q is a ratio): the next topology is used
            raise RuntimeError("T1 %s: coordinate search found no strictly better design" % name)
        wit = {"ordinary": witness_entry(env, ref_d, "best of %d sampled sizings around the AnalogGym "
                                         "default (log-uniform x/3..x3); the spec is set just inside "
                                         "its measured performance" % n_samples),
               "better": witness_entry(env, better, "ordinary + coordinate search (x0.8 / x1.25 per "
                                       "parameter, 360 ngspice calls), feasible objective gains only")}
    return make_record(
        env, problem_id=pid, family=FAMILY, split=split, group_id="T1/%s" % name,
        source={"name": "AnalogGym", "url": "https://github.com/CODA-Team/AnalogGym",
                "licence": "BSD-3-Clause", "row_id": name, "commit": "0a9d1390ade361e2b4a2d33181e22367edbb8afc"},
        generator={"name": "t1_analog.make_problem", "version": "v1", "seed": seed, "index": index,
                   "start": start, "start_rule": "forced" if start_kind else "index parity",
                   "n_samples": n_samples},
        spec=spec, brief_text=env.brief(), design0=design0, objective=objective, constraints=cons,
        validity_envelope={"simulation": "operating point and AC converge; loop crosses 0 dB"},
        budget_B=BUDGET_B, witnesses=wit, extra={"start": start})

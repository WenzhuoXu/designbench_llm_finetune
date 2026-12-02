"""Read the vendored AnalogGym sky130 netlists (BSD-3, topologies/LICENSE)
into device groups, bias sources, capacitors and resistors."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "topologies")
_SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "meg": 1e6, "g": 1e9}

AMP_ORDER = ["Leung_NMCF_Pin_3", "Leung_NMCNR_Pin_3", "Fan_SMC_Pin_3", "HoiLee_AFFC_Pin_3",
             "Peng_IAC_Pin_3", "Ramos_PFC_Pin_3", "Sau_CFCC_Pin_3", "Peng_TCFC_Pin_3",
             "Leung_DFCFC1_Pin_3", "Leung_DFCFC2_Pin_3", "Peng_ACBC_Pin_3", "Qu_LEC_Pin_3",
             "Qu2017_AZC_Pin_3", "Song_DACFC_Pin_3", "Tan_CLIA_Pin_3", "Yan_AZ_Pin_3",
             "Alfio_RAFFC_Pin_3"]
LDO_ORDER = ["ldo_simple", "ldo_folded_cascode", "ldo_1", "ldo_2"]


def si(v: str) -> float:
    s = v.strip().strip("'\"").lower()
    m = re.match(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(meg|[fpnumkg])?[a-z]*$", s)
    if not m:
        raise ValueError(v)
    return float(m.group(1)) * (_SI[m.group(2)] if m.group(2) else 1.0)


@dataclass
class Device:
    name: str                 # verb id, e.g. gm1_P or M3
    type: str                 # nfet / pfet
    W: str                    # parameter names
    L: str
    M: str
    instances: List[Tuple[str, str, str, str, str, str, str]] = field(default_factory=list)
    tied_to: Optional[str] = None     # LDO: sized by another device's parameters
    model: str = ""


@dataclass
class Topology:
    name: str
    kind: str                       # amp / ldo
    subckt: str
    pins: List[str]
    netlist: str
    defaults: Dict[str, float]      # design parameters (independent ones)
    exprs: Dict[str, str]           # tied parameters (LDO: W_M2=W_M1)
    devices: Dict[str, Device]
    bias: Dict[str, Tuple[str, str]]       # verb id -> (param, unit: uA | V)
    caps: Dict[str, Tuple[str, str]]       # verb id -> (param, unit: pF | MIM10 | MIM30)
    res: Dict[str, Tuple[str, str]]        # verb id -> (param, unit: kohm | HPO)
    conditions: Dict[str, float]


def _parse_params(text: str) -> Tuple[Dict[str, float], Dict[str, str]]:
    vals, exprs = {}, {}
    body = " ".join(l[1:] if l.startswith("+") else l for l in text.splitlines()
                    if not l.strip().startswith("*"))
    body = re.sub(r"\.param", " ", body, flags=re.IGNORECASE)
    for k, v in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*('[^']*'|\S+)", body):
        try:
            vals[k] = si(v)
        except ValueError:
            exprs[k] = v.strip("'")
    return vals, exprs


def _dev_lines(net: str):
    for line in net.splitlines():
        s = line.strip()
        if s.lower().startswith("x") and "sky130_fd_pr__" in s and ("fet" in s):
            toks = s.split()
            model = next(t for t in toks if t.startswith("sky130_fd_pr__"))
            i = toks.index(model)
            nodes = toks[1:i]
            kv = dict((a.lower(), b) for a, b in re.findall(r"(\w+)\s*=\s*('[^']*'|\S+)", " ".join(toks[i + 1:])))
            yield toks[0], nodes, model, kv


def load_amp(name: str) -> Topology:
    net = open(os.path.join(HERE, "amp", "netlist", name + ".spice")).read()
    vals, _ = _parse_params(open(os.path.join(HERE, "amp", "vars", name + ".param")).read())
    sub = re.search(r"^\.subckt\s+(\S+)\s+(.*)$", net, flags=re.IGNORECASE | re.MULTILINE)
    devices: Dict[str, Device] = {}
    roots: Dict[str, str] = {}
    for inst, nodes, model, kv in _dev_lines(net):
        ids = re.findall(r"MOSFET_\d+_\d+_[LWM]_\w+?_[NP]MOS", " ".join(kv.values()))
        root = re.sub(r"_[LWM]_", "_", ids[0])
        m = re.match(r"MOSFET_\d+_\d+_(\w+)_([NP])MOS", root)
        did = "%s_%s" % (m.group(1), m.group(2))
        if did in devices and roots[did] != root:
            did = root
        roots[did] = root
        a, b = root.split("_", 3)[1:3]
        pre = "MOSFET_%s_%s_" % (a, b)
        suf = "_" + root.split("_", 3)[3]
        d = devices.setdefault(did, Device(did, "pfet" if "pfet" in model else "nfet",
                                           pre + "W" + suf, pre + "L" + suf, pre + "M" + suf, model=model))
        mexpr = kv.get("m", "1").strip("'")
        mult = mexpr.replace(d.M, "m")
        d.instances.append((inst, nodes[0], nodes[1], nodes[2], nodes[3], model, mult or "m"))
    bias, caps, res = {}, {}, {}
    for k in vals:
        mm = re.match(r"CURRENT_(\d+)_BIAS", k)
        if mm:
            bias["I%s" % mm.group(1)] = (k, "uA")
        mm = re.match(r"CAPACITOR_(\d+)$", k)
        if mm and re.search(r"'%s'" % k, net):
            caps["C%s" % mm.group(1)] = (k, "pF")
        mm = re.match(r"RESISTOR_(\d+)$", k)
        if mm and re.search(r"'%s'" % k, net):
            res["R%s" % mm.group(1)] = (k, "kohm")
    used = set()
    for d in devices.values():
        used |= {d.W, d.L, d.M}
    for _, (p, _) in list(bias.items()) + list(caps.items()) + list(res.items()):
        used.add(p)
    defaults = {k: v for k, v in vals.items() if k in used}
    cond = {"CLOAD": vals.get("CLOAD", 10e-12), "VCM": vals.get("VCM", 0.45)}
    return Topology(name, "amp", sub.group(1), sub.group(2).split(), net, defaults, {}, devices,
                    bias, caps, res, cond)


LDO_COND = {
    "ldo_simple": {"VDD": 2.0, "VREF": 1.8, "IMAX": 10e-3, "IMIN": 10e-6, "VLO": 1.8, "VHI": 2.2},
    "ldo_folded_cascode": {"VDD": 2.0, "VREF": 1.8, "IMAX": 10e-3, "IMIN": 10e-6, "VLO": 1.8, "VHI": 2.2},
    "ldo_1": {"VDD": 1.8, "VREF": 0.4, "IMAX": 100e-3, "IMIN": 1e-3, "VLO": 1.62, "VHI": 1.98},
    "ldo_2": {"VDD": 1.8, "VREF": 1.6, "IMAX": 100e-3, "IMIN": 1e-3, "VLO": 1.62, "VHI": 1.98},
}


def load_ldo(name: str) -> Topology:
    net = open(os.path.join(HERE, "ldo", name + ".spice")).read()
    vals, exprs = _parse_params(open(os.path.join(HERE, "ldo", name + ".param")).read())
    sub = re.search(r"^\.subckt\s+(\S+)\s+(.*)$", net, flags=re.IGNORECASE | re.MULTILINE)
    devices: Dict[str, Device] = {}
    for inst, nodes, model, kv in _dev_lines(net):
        w = kv.get("w", "").strip("'")
        did = w[2:] if w.upper().startswith("W_") else inst[1:]
        d = Device(did, "pfet" if "pfet" in model else "nfet", "W_" + did, "L_" + did, "M_" + did,
                   model=model)
        d.instances.append((inst, nodes[0], nodes[1], nodes[2], nodes[3], model, "m"))
        tie = exprs.get("W_" + did)
        if tie and tie.upper().startswith("W_"):
            d.tied_to = tie[2:]
        devices[did] = d
    bias, caps, res = {}, {}, {}
    for k in vals:
        if k in ("Vb", "Vb1", "Vb2"):
            bias[k] = (k, "V")
        elif k == "current_0_bias":
            bias["Ib"] = (k, "uA")
        elif k == "M_CL":
            caps["CL"] = (k, "MIM30")
        elif k.startswith("M_C"):
            caps[k[2:]] = (k, "MIM10" if k != "M_C0" or name != "ldo_2" else "MIM30")
        elif k.startswith("M_R"):
            res[k[2:]] = (k, "HPO")
    defaults = dict(vals)
    return Topology(name, "ldo", sub.group(1), sub.group(2).split(), net, defaults, exprs, devices,
                    bias, caps, res, dict(LDO_COND[name]))


def load(name: str) -> Topology:
    return load_ldo(name) if name.startswith("ldo") else load_amp(name)

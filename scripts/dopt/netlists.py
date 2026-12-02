"""Netlist readers and a topology signature shared by every T1 source (W1 ingest).

Every reader returns a flat device list [(type, [(role, net), ...]), ...] with
  type in {nmos, pmos, npn, pnp, res, cap, ind, isrc}   (voltage sources are test-bench elements and are dropped)
  role: 'G' gate, 'C' channel (drain and source alike: sources disagree on which end is which), 'B' bulk, 'T' a
        two-terminal end, 'Bc'/'Bb'/'Be' bipolar pins
topology_signature() is a Weisfeiler-Lehman hash of the device-net graph without bulk pins (bulk ties are a netlist
convention), with supply nets labelled positive / negative and every other net unlabelled. Two circuits with the same
signature have the same device-level connectivity; circuits that differ only in a bias network do not match.
"""
import hashlib
import re
from collections import defaultdict

SUPPLY_P = {"vdd", "vdda", "avdd", "vcc", "vdd!", "vdd_", "vddh", "vpwr", "sourcepmos"}  # sourcePmos: LOADBench
SUPPLY_N = {"0", "gnd", "gnda", "agnd", "vss", "vssa", "gnd!", "vss!", "vgnd", "sourcenmos"}


def _h(s, n=16):
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def mos_type(model):
    m = model.lower()
    if any(k in m for k in ("pfet", "pch", "pmos")):
        return "pmos"
    if any(k in m for k in ("nfet", "nch", "nmos")):
        return "nmos"
    return None


def element(name, nodes, model):
    """(type, pins) for one primitive, or None (voltage source, unknown)."""
    first = name[0].lower()
    mt = mos_type(model) if model else None
    if mt and len(nodes) >= 4:
        d, g, s, b = nodes[:4]
        return mt, [("C", d), ("G", g), ("C", s), ("B", b)]
    lm = (model or "").lower()
    if "npn" in lm or "pnp" in lm:
        t = "npn" if "npn" in lm else "pnp"
        return t, [("Bc", nodes[0]), ("Bb", nodes[1]), ("Be", nodes[2])]
    if first == "c" or "cap" in lm or lm == "capacitor":
        return "cap", [("T", nodes[0]), ("T", nodes[1])]
    if first == "r" or lm.startswith("res") or lm == "resistor":
        return "res", [("T", nodes[0]), ("T", nodes[1])]
    if first == "l" or lm == "inductor":
        return "ind", [("T", nodes[0]), ("T", nodes[1])]
    if first == "i" or lm == "isource":
        return "isrc", [("T", nodes[0]), ("T", nodes[1])]
    return None


def _flatten(items, subckts, prefix, netmap, out, depth=0):
    for name, nodes, model in items:
        nodes = [netmap.get(n, n if n.lower() in SUPPLY_P | SUPPLY_N else prefix + n) for n in nodes]
        if model in subckts and depth < 20:
            sc = subckts[model]
            sub = dict(zip(sc["ports"], nodes))
            _flatten(sc["items"], subckts, prefix + name + ".", sub, out, depth + 1)
            continue
        e = element(name, nodes, model)
        if e:
            out.append(e)


def parse_spectre(text):
    """SLIC netlists: 'subckt NAME ports' ... 'ends NAME'; 'NAME (nodes) model params'."""
    subckts, top, cur = {}, [], None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("*"):
            continue
        if s.startswith("subckt "):
            p = s.split()
            cur = p[1]
            subckts[cur] = {"ports": p[2:], "items": []}
            continue
        if s.startswith("ends"):
            cur = None
            continue
        m = re.match(r"(\S+)\s*\(([^)]*)\)\s*(\S+)", s)
        if not m:
            continue
        it = (m.group(1), m.group(2).split(), m.group(3))
        (subckts[cur]["items"] if cur else top).append(it)
    out = []
    if top:
        _flatten(top, subckts, "", {}, out)
    else:  # a bare subckt file: flatten its last definition with its own ports as nets
        for name, sc in subckts.items():
            last = name
        _flatten(subckts[last]["items"], subckts, "", {p: p for p in subckts[last]["ports"]}, out)
    return out


def spice_lines(text):
    lines = []
    for raw in text.replace("\r", "").split("\n"):
        s = raw.strip()
        if not s or s.startswith("*"):
            continue
        s = s.split(";")[0].split("$ ")[0].rstrip()
        s = re.sub(r"'[^']*'", "''", s)  # quoted and braced parameter expressions may contain spaces
        s = re.sub(r"\{[^}]*\}", "{}", s)
        if s.startswith("+") and lines:
            lines[-1] += " " + s[1:].strip()
        else:
            lines.append(s)
    return lines


def parse_spice(text, top_subckt=None):
    """ngspice netlists (AnalogGym, LOADBench): .subckt/.ends, M/X/C/R/L/I/V elements."""
    subckts, top, cur = {}, [], None
    for s in spice_lines(text):
        low = s.lower()
        if low.startswith(".subckt"):
            p = [t for t in s.split()[1:] if "=" not in t]
            cur = p[0]
            subckts[cur] = {"ports": p[1:], "items": []}
            continue
        if low.startswith(".ends"):
            cur = None
            continue
        if s.startswith("."):
            continue
        toks = [t for t in re.split(r"\s+", s) if t]
        name = toks[0]
        rest = [t for t in toks[1:] if "=" not in t]
        if not rest:
            continue
        k = name[0].lower()
        if k == "m":
            it = (name, rest[:4], rest[4] if len(rest) > 4 else "")
        elif k == "x":
            it = (name, rest[:-1], rest[-1])
        elif k in "crli":
            it = (name, rest[:2], rest[2] if len(rest) > 2 and not re.match(r"^[\d.]", rest[2]) else "")
        elif k == "q":
            it = (name, rest[:3], rest[-1])
        else:
            continue
        (subckts[cur]["items"] if cur else top).append(it)
    out = []
    if top_subckt and top_subckt in subckts:
        sc = subckts[top_subckt]
        _flatten(sc["items"], subckts, "", {p: p for p in sc["ports"]}, out)
    elif top:
        _flatten(top, subckts, "", {}, out)
    elif subckts:
        last = list(subckts)[-1]
        sc = subckts[last]
        _flatten(sc["items"], subckts, "", {p: p for p in sc["ports"]}, out)
    return out


def from_netlist_json(nj):
    """pphilip/analog-circuits-sky130 netlist_json (typed-pin primitive)."""
    out = []
    for d in nj.get("devices", []):
        t = d.get("type")
        pins = {p["role"]: p["net"] for p in d.get("pins", [])}
        if t in ("nmos", "pmos"):
            out.append((t, [("C", pins.get("D")), ("G", pins.get("G")), ("C", pins.get("S")), ("B", pins.get("B"))]))
        elif t in ("npn", "pnp"):
            out.append((t, [("Bc", pins.get("C")), ("Bb", pins.get("B")), ("Be", pins.get("E"))]))
        elif t in ("res", "cap", "ind", "isrc"):
            ends = [p["net"] for p in d.get("pins", [])][:2]
            out.append((t, [("T", n) for n in ends]))
    return [(t, [(r, n) for r, n in pins if n is not None]) for t, pins in out]


def _net_label(n):
    leaf = n.lower().split(".")[-1]
    if leaf in SUPPLY_P:
        return "VP"
    if leaf in SUPPLY_N:
        return "VN"
    return "N"


def topology_signature(devices, rounds=4):
    adj = defaultdict(list)
    lab = {}
    for i, (t, pins) in enumerate(devices):
        lab[("d", i)] = t
        for role, n in pins:
            if role == "B":
                continue
            adj[("d", i)].append((role, ("n", n)))
            adj[("n", n)].append((role, ("d", i)))
    for v in list(adj):
        if v[0] == "n":
            lab[v] = _net_label(v[1])
    for _ in range(rounds):
        lab = {v: _h(lab[v] + "|" + ",".join(sorted(r + ":" + lab[u] for r, u in adj[v]))) for v in lab}
    counts = defaultdict(int)
    for t, _ in devices:
        counts[t] += 1
    return _h(",".join(sorted(lab.values())), 20), dict(counts)

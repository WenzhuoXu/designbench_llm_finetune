"""W1 data ingest, step 2: problem records (spec_v1 §2) from the downloaded sources.

    python build_records.py --root /project/community/wxu2/dopt SOURCE [SOURCE ...]
    python build_records.py --root ... --assign        (after every source: groups -> splits, final files, summary)

Sources: slic, analoggym, sky130, loadbench (T1); rae2822, airfoil_v0, airfrans (T2); engibench (heldout_sim).
Per source, step 1 writes ROOT/data/records/stage/<source>.jsonl.gz (records without a split) and, where the source
carries measured designs, ROOT/data/archives/<family>/<source>.jsonl.gz (one line per measured design: group_id,
design, reading, provenance), the pool that shared prior evaluations, exact-match answers and witnesses are drawn
from once the per-family count and selection rule are fixed. --assign joins the groups across sources, assigns splits
by group and writes ROOT/data/records/{T1,T2}.jsonl.gz, ROOT/data/heldout_sim/records/engibench.jsonl.gz and
ROOT/data/records/SUMMARY.json.

Rules this file fixes (W1, 12-02):
- group_id: T1 = a topology group: circuits whose device-level graph has the same signature (netlists.py) are one
  group across all sources; AnalogGym's circuits and their sky130 copies are one group by name as well.
  T2 = a geometry group: RAE2822 is one group (every configuration is a perturbation of one baseline); AirfRANS and
  airfoil_v0 shapes are grouped by a rounded thickness/camber signature, joined across sources when equal.
- splits by group, per family: whole groups in the order of sha1(salt + group_id) fill heldout_problem, then dev,
  up to 10 % of the family's records each (a group that would overshoot is skipped), the rest train. Two fixed
  exceptions: groups that contain a SLIC in-distribution topology are train (the SLIC
  benchmark's IID cohort is those topologies; spec §8b), groups that match a SLIC held-out (OOD) topology are
  heldout_problem (never trained). heldout_sim is EngiBench only.
- fields that need the solver of record stay empty (reading0, witnesses where no same-solver archive exists, limits
  that are defined relative to reading0) and are listed in each record's 'missing'.
"""
import argparse
import collections
import glob
import gzip
import hashlib
import io
import json
import math

import os
import re
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import netlists as NL  # noqa: E402

GEN_NAME, GEN_VERSION = "dopt_w1_ingest", "w1.0"
SPLIT_SALT = "dopt-w1-split-v1|"
FRAC_HELDOUT, FRAC_DEV = 0.10, 0.10
T1_GRAMMAR, T2_GRAMMAR = "T1.sizing.v1", "T2.airfoil.v1"
COMMON_MISSING = {
    "budget_B": "per-family call budget B is not fixed in spec_v1",
    "think_budget_tokens": "per-call thinking budget is not fixed in spec_v1",
    "prior_evals": "count and selection rule per family are not fixed in spec_v1; the pool is archive_ref",
}


def sha1(s):
    return hashlib.sha1(s.encode()).hexdigest()


def jdump(o):
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"), default=float)


class Ctx:
    def __init__(self, root):
        self.root = root
        self.data = os.path.join(root, "data")

    def src(self, name):
        for d in ("raw", "heldout_sim/raw"):
            p = os.path.join(self.data, d, name, "_source.json")
            if os.path.exists(p):
                m = json.load(open(p))
                m.pop("record", None)
                return m
        raise FileNotFoundError("source %s not downloaded (no _source.json)" % name)

    def raw(self, name, *p):
        base = os.path.join(self.data, "heldout_sim/raw" if name.startswith("engibench") else "raw", name)
        return os.path.join(base, *p)


def source_block(meta, row_id, file=None, extra=None):
    b = {"name": meta["source"], "url": meta.get("url"), "licence": meta.get("licence"), "row_id": row_id,
         "revision": meta.get("revision") or meta.get("doi"), "file": file}
    if extra:
        b.update(extra)
    return b


def record(family, source, row_key, **kw):
    r = collections.OrderedDict()
    r["problem_id"] = "%s:%s:%s" % (family, source["name"], row_key)
    r["family"] = family
    r["split"] = None
    r["group_id"] = kw.pop("group_id")
    r["source"] = source
    r["generator"] = kw.pop("generator", {"name": GEN_NAME, "version": GEN_VERSION, "seed": None})
    r["solver"] = kw.pop("solver")
    r["scenario_seed"] = kw.pop("scenario_seed", None)
    r["brief_text"] = kw.pop("brief_text")
    r["grammar_id"] = kw.pop("grammar_id")
    r["design0"] = kw.pop("design0")
    r["reading0"] = kw.pop("reading0", None)
    r["prior_evals"] = kw.pop("prior_evals", [])
    r["objective"] = kw.pop("objective")
    r["constraints"] = kw.pop("constraints")
    r["validity_envelope"] = kw.pop("validity_envelope", None)
    r["budget_B"] = None
    r["think_budget_tokens"] = None
    r["witnesses_private"] = kw.pop("witnesses_private", {"ordinary": None, "better": None})
    miss = dict(COMMON_MISSING)
    r0_why = kw.pop("reading0_missing", "needs the solver of record (solver build workstream)")
    w_why = kw.pop("witness_missing", "needs the solver of record (solver build workstream)")
    if r["reading0"] is None:
        miss["reading0"] = r0_why
    w = r["witnesses_private"]
    if not (w.get("ordinary") and w.get("better")):
        miss["witnesses_private"] = w_why
    miss.update(kw.pop("missing", {}))
    r["missing"] = miss
    r["archive_ref"] = kw.pop("archive_ref", None)
    r["group_keys"] = kw.pop("group_keys", [])
    r["meta"] = kw.pop("meta", {})
    assert not kw, kw
    return r


class Writer:
    def __init__(self, ctx, name, family):
        self.ctx, self.name, self.family = ctx, name, family
        os.makedirs(os.path.join(ctx.data, "records", "stage"), exist_ok=True)
        self.path = os.path.join(ctx.data, "records", "stage", name + ".jsonl.gz")
        self.f = gzip.open(self.path + ".tmp", "wt", encoding="utf-8")
        self.n = 0
        self.arch = None
        self.na = 0

    def add(self, r):
        self.f.write(jdump(r) + "\n")
        self.n += 1

    def archive(self, row):
        if self.arch is None:
            d = os.path.join(self.ctx.data, "archives", self.family)
            os.makedirs(d, exist_ok=True)
            self.apath = os.path.join(d, self.name + ".jsonl.gz")
            self.arch = gzip.open(self.apath + ".tmp", "wt", encoding="utf-8")
        self.arch.write(jdump(row) + "\n")
        self.na += 1

    def close(self, stats):
        self.f.close()
        os.replace(self.path + ".tmp", self.path)
        if self.arch:
            self.arch.close()
            os.replace(self.apath + ".tmp", self.apath)
        stats = dict(stats, records=self.n, archive_rows=self.na)
        json.dump(stats, open(self.path.replace(".jsonl.gz", ".stats.json"), "w"), indent=1)
        print("[%s] records %d, archive rows %d" % (self.name, self.n, self.na), flush=True)
        for k, v in sorted(stats.items()):
            if k not in ("records", "archive_rows"):
                print("   %s: %s" % (k, v), flush=True)


def num(v):
    """'479.6n' / '2.8u' / '1.2' / 1e-6 -> float (SI suffixes)."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.match(r"^\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*([a-zA-Z]*)", str(v))
    if not m:
        return None
    x = float(m.group(1))
    suf = m.group(2).lower()
    mult = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "meg": 1e6, "g": 1e9, "t": 1e12}
    if suf.startswith("meg"):
        return x * 1e6
    return x * mult.get(suf[:1], 1.0) if suf else x


def fmt_constraints(cs):
    out = []
    for c in cs:
        lim = c["limit"]
        lim = ("%g" % lim) if isinstance(lim, (int, float)) else ("(%s)" % c.get("limit_rule", "pending"))
        out.append("  %-26s %s %s %s" % (c["name"], c["op"], lim, c.get("units") or ""))
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------------------- T1 SLIC
SLIC_FILES = ["standard/train.parquet", "hard/train.parquet"]  # the training cohort; validation = half of test_iid


def slic_topology_sigs(ctx):
    """{topology: (signature, held_out)} from the release's topologies/ folder (all 41, incl. the 7 OOD ones)."""
    import csv
    out = {}
    with open(ctx.raw("slic", "topologies.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            net = open(ctx.raw("slic", row["netlist"]), encoding="utf-8").read()
            sig, counts = NL.topology_signature(NL.parse_spectre(net))
            out[row["topology"]] = (sig, row["held_out"].strip() == "yes", counts)
    return out


def build_slic(ctx):
    import pyarrow.parquet as pq
    meta = ctx.src("slic")
    W = Writer(ctx, "slic", "T1")
    st = collections.Counter()
    topo = slic_topology_sigs(ctx)
    json.dump({t: {"signature": s, "held_out": h, "devices": c} for t, (s, h, c) in topo.items()},
              open(os.path.join(ctx.data, "records", "stage", "slic_topologies.json"), "w"), indent=1)
    for fn in SLIC_FILES:
        rows = pq.read_table(ctx.raw("slic", fn), columns=["task_id", "extra_info"]).to_pylist()
        for row in rows:
            ei = row["extra_info"]
            ek = ei["env_kwargs"]
            tp, tg, td = ek["topology"], ek["target"], ek["task_data"]
            sig, held_out, _ = topo[tp]
            if held_out:  # cannot happen in a train file; kept as a stop
                raise SystemExit("SLIC held-out topology in a training file: %s" % row["task_id"])
            netlist = td["structure"]["netlist"]
            params = {k: v for k, v in (td["initial_state"]["params"] or {}).items() if v is not None}
            tun = {d: p for d, p in (td["admissible_actions"]["netlist"]["params_by_target"] or {}).items() if p}
            cons = [
                {"name": "gain_dB", "op": ">=", "limit": tg["gain_min"], "units": "dB"},
                {"name": "bandwidth_MHz", "op": ">=", "limit": tg["bandwidth_min"], "units": "MHz"},
                {"name": "phase_margin_deg", "op": ">=", "limit": tg["phase_margin_min_deg"], "units": "deg"},
                {"name": "phase_margin_deg", "op": "<=", "limit": tg["phase_margin_max_deg"], "units": "deg"},
                {"name": "power_uW", "op": "<=", "limit": tg["power_max"], "units": "uW"},
            ]
            obj = {"name": "power_uW", "units": "uW", "direction": "min"}
            fam = fn.split("/")[0]
            brief = ("DESIGN BRIEF  amplifier sizing  (%s)\n"
                     "Technology: PTM 65 nm bulk CMOS (model card 65nm_bulk), VDD %s V.\n"
                     "Circuit (Spectre netlist):\n%s\n"
                     "Sizable parameters: %s\n"
                     "Specifications:\n%s\n"
                     "Objective: minimize %s (%s) among designs that meet every specification.") % (
                tp, params.get("vdd", "?"), netlist,
                "; ".join("%s: %s" % (d, ", ".join(p)) for d, p in sorted(tun.items())),
                fmt_constraints(cons), obj["name"], obj["units"])
            r = record(
                "T1", source_block(meta, row["task_id"], fn, {"cohort": fam,
                                                             "reported_reading0": td["initial_state"]["metrics"],
                                                             "start_class": ei.get("initial_state_class"),
                                                             "goal_level": ei.get("goal_level")}),
                row["task_id"], group_id="T1:sig:" + sig, group_keys=["T1:sig:" + sig, "T1:slic:" + tp],
                solver={"name": "ngspice", "version": None,
                        "settings": {"model_card": "slic ptm-cards/65nm_bulk.scs (PTM 65 nm bulk)",
                                     "testbench": "SLIC released evaluator (slic-agent repository)",
                                     "vdd": num(params.get("vdd"))}},
                brief_text=brief, grammar_id=T1_GRAMMAR,
                design0={"format": "spectre_params", "topology": tp, "netlist": netlist, "params": params,
                         "tunable": tun, "pdk": "PTM65"},
                objective=obj, constraints=cons,
                validity_envelope={"source_action_step_percent": td["admissible_actions"]["netlist"]["constraints"],
                                   "parameter_bounds": None},
                missing={"validity_envelope.parameter_bounds": "SLIC states step limits, not absolute W/L/I bounds; "
                                                               "node floors come with the T1 env"},
                meta={"topology": tp, "pdk": "PTM65", "slic_split": "train", "slic_family": fam,
                      "slic_topology_held_out": held_out})
            W.add(r)
            st["rows " + fn] += 1
            st["start_class " + str(ei.get("initial_state_class"))] += 1
    st["topologies"] = len({t for t, v in topo.items() if not v[1]})
    st["signatures distinct (all 41 topologies)"] = len({v[0] for v in topo.values()})
    W.close(st)


# ------------------------------------------------------------------------------------------------------ T1 AnalogGym
def analoggym_targets(path):
    """{class name: {targets, base, CL, Vdd, bounds_text}} from RGNN_RL/ckt_graphs.py (literal assignments only)."""
    import ast
    tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        info = {"targets": {}, "base": {}, "consts": {}, "bounds": {}}
        for f in node.body:
            if not (isinstance(f, ast.FunctionDef) and f.name == "__init__"):
                continue
            for st in ast.walk(f):
                if not isinstance(st, ast.Assign) or len(st.targets) != 1:
                    continue
                t = st.targets[0]
                if not (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"):
                    continue
                try:
                    v = ast.literal_eval(st.value)
                except Exception:
                    v = None
                a = t.attr
                if a.endswith("_target") and isinstance(v, (int, float)):
                    info["targets"][a[:-7]] = v
                elif a.endswith("_base") and isinstance(v, (int, float)):
                    info["base"][a[:-5]] = v
                elif a in ("CL", "Vdd", "GND") and isinstance(v, (int, float)):
                    info["consts"][a] = v
                elif a in ("action_space_low", "action_space_high"):
                    info["bounds"][a] = ast.get_source_segment(open(path, encoding="utf-8", errors="replace").read(),
                                                               st.value)
        out[node.name] = info  # a repeated class name keeps the last definition, as Python does
    return out


# AnalogGym amplifier metric -> (constraint name, op, units); 'Power' is the objective, never a constraint here.
AG_AMP = {"dcgain": ("dc_gain_dB", ">=", "dB"), "GBW": ("gbw_Hz", ">=", "Hz"),
          "phase_margin": ("phase_margin_deg", ">=", "deg"), "PSRP": ("psrr_pos_dB", "<=", "dB"),
          "PSRN": ("psrr_neg_dB", "<=", "dB"), "cmrrdc": ("cmrr_dB", "<=", "dB"), "vos": ("offset_V", "<=", "V"),
          "TC": ("temp_coeff", "<=", "1/K"), "settlingTime": ("settling_time_s", "<=", "s"),
          "sr": ("slew_rate_V_per_us", ">=", "V/us")}
AG_LDO = {"LDR": ("load_regulation", "<=", None), "LNR": ("line_regulation", "<=", None),
          "vos": ("offset_V", "<=", "V"), "PSRR": ("psrr_dB", "<=", "dB"), "GBW": ("gbw_Hz", ">=", "Hz"),
          "phase_margin": ("phase_margin_deg", ">=", "deg"), "v_undershoot": ("undershoot_V", "<=", "V"),
          "v_overshoot": ("overshoot_V", "<=", "V"), "Power_maxload": ("power_maxload_W", "<=", "W")}


def parse_params_file(text):
    out = {}
    for s in NL.spice_lines(text):
        for k, v in re.findall(r"([A-Za-z_][\w]*)\s*=\s*([^\s]+)", s):
            out[k] = v
    return out


def build_analoggym(ctx):
    import pyarrow.parquet as pq
    meta = ctx.src("analoggym")
    co = ctx.raw("analoggym", "checkout")
    W = Writer(ctx, "analoggym", "T1")
    st = collections.Counter()
    tg = analoggym_targets(os.path.join(co, "RGNN_RL", "ckt_graphs.py"))
    json.dump(tg, open(os.path.join(ctx.data, "records", "stage", "analoggym_targets.json"), "w"), indent=1)
    amp = os.path.join(co, "AnalogGym", "Amplifier")
    ldo = os.path.join(co, "AnalogGym", "Low Dropout Regulator")
    circuits = []
    for f in sorted(os.listdir(os.path.join(amp, "spice_netlist"))):
        key = f.split("_")[1] if f.count("_") >= 3 else f
        cls = "GraphAMP" + key.upper()
        dv = os.path.join(amp, "design_variables", f)
        circuits.append(("amp", f, os.path.join(amp, "spice_netlist", f), dv if os.path.exists(dv) else None,
                         cls, os.path.join(amp, "amp_spice_testbench", "TB_Amplifier_ACDC.cir")))
    for f in sorted(os.listdir(os.path.join(ldo, "design_variables"))):
        if f == "LDO_variables.txt":
            continue
        n = f[:-4]  # LDO layout: the subcircuit is design_variables/<n>.txt, its sizes spice_netlist/<n>_vars.spice
        circuits.append(("ldo", n, os.path.join(ldo, "design_variables", f),
                         os.path.join(ldo, "spice_netlist", n + "_vars.spice"), "GraphLDOtestbench",
                         os.path.join(ldo, "ldo_spice_testbench", n + "_acdc.cir")))
    # the sky130 release carries these circuits re-simulated under its own test bench: their sized netlists are extra
    # starts for the same problem (their readings are under another test bench, so they are not reading0)
    sky = collections.defaultdict(list)
    for split in ("train", "validation", "test"):
        t = pq.read_table(ctx.raw("sky130", "default", "%s-00000-of-00001.parquet" % split),
                          columns=["circuit_id", "base_circuit_id", "source_dataset", "netlist_json", "sim_params"])
        for r in t.to_pylist():
            if r["source_dataset"] == "analoggym":
                sky[r["base_circuit_id"]].append(r)
    used_sky = set()
    for kind, name, netf, dvf, cls, tbf in circuits:
        if not os.path.exists(netf):
            st["skipped: netlist file missing"] += 1
            continue
        nettext = open(netf, encoding="utf-8", errors="replace").read()
        nettext_full = nettext
        devs = NL.parse_spice(nettext)
        sig, counts = NL.topology_signature(devs)
        params = parse_params_file(open(dvf, encoding="utf-8", errors="replace").read()) if dvf else {}
        if cls not in tg or not tg[cls]["targets"]:
            st["skipped: no target class in ckt_graphs.py (%s)" % cls] += 1
            continue
        info = tg[cls]
        table = AG_AMP if kind == "amp" else AG_LDO
        cons = []
        for k, v in sorted(info["targets"].items()):
            if k in table:
                nm, op, u = table[k]
                cons.append({"name": nm, "op": op, "limit": v, "units": u, "source_key": k + "_target"})
            else:
                st["targets not used as constraints: " + k] += 1
        obj = ({"name": "power_W", "units": "W", "direction": "min"} if kind == "amp" else
               {"name": "power_minload_W", "units": "W", "direction": "min"})
        if kind == "ldo" and "Power_minload" in info["targets"]:
            cons.append({"name": "power_minload_W", "op": "<=", "limit": info["targets"]["Power_minload"],
                         "units": "W", "source_key": "Power_minload_target"})
        if kind == "amp" and "Power" in info["targets"]:
            cons.append({"name": "power_mW", "op": "<=", "limit": info["targets"]["Power"], "units": "mW",
                         "source_key": "Power_target"})
        gid = "T1:sig:" + sig
        sky_id = "analoggym_%s_%s" % (kind, name.lower())
        brief = ("DESIGN BRIEF  %s sizing  (AnalogGym %s)\n"
                 "Technology: SkyWater SKY130 (open_pdks), tt corner, VDD %s V, load %s.\n"
                 "Circuit (ngspice subcircuit):\n%s\n"
                 "Sizable parameters (current value): %s\n"
                 "Specifications:\n%s\n"
                 "Objective: minimize %s (%s) among designs that meet every specification.") % (
            "amplifier" if kind == "amp" else "LDO regulator", name, info["consts"].get("Vdd", 1.8),
            ("%s pF" % info["consts"]["CL"]) if "CL" in info["consts"] else "per test bench", nettext.strip(),
            ", ".join("%s=%s" % kv for kv in sorted(params.items())), fmt_constraints(cons), obj["name"], obj["units"])
        starts = [("default", {"format": "spice_params", "circuit": name, "netlist": nettext_full, "params": params,
                               "pdk": "sky130"}, {"start": "AnalogGym design_variables file"})]
        for sr in sorted(sky.get(sky_id, []), key=lambda r: r["circuit_id"]):
            sp = json.loads(sr["sim_params"])
            starts.append((sr["circuit_id"], {"format": "netlist_json", "circuit": name, "netlist_json":
                                              json.loads(sr["netlist_json"]), "pdk": "sky130",
                                              "sweep": sp.get("sweep")},
                           {"start": "sky130 release sweep point (design scales only; its test-bench scales and "
                                     "reading are not this problem's)", "sky130_row": sr["circuit_id"]}))
            used_sky.add(sr["circuit_id"])
        for key, d0, extra in starts:
            r = record(
                "T1", source_block(meta, "%s/%s" % (kind, name), os.path.relpath(netf, ctx.root),
                                   dict(extra, targets_from="RGNN_RL/ckt_graphs.py class %s" % cls)),
                "%s/%s/%s" % (kind, name, key), group_id=gid, group_keys=[gid, "T1:analoggym:" + sky_id],
                solver={"name": "ngspice", "version": None,
                        "settings": {"pdk": "sky130 (open_pdks), tt", "testbench": os.path.relpath(tbf, ctx.root),
                                     "vdd": info["consts"].get("Vdd"), "cload_pF": info["consts"].get("CL"),
                                     "ngspice_min_version": 42}},
                brief_text=brief, grammar_id=T1_GRAMMAR, design0=d0, objective=obj, constraints=cons,
                validity_envelope={"source_bounds_text": info["bounds"] or None},
                meta={"topology": name, "kind": kind, "pdk": "sky130", "devices": counts})
            W.add(r)
            st["records " + kind] += 1
        st["circuits " + kind] += 1
    st["sky130 analoggym rows used as starts"] = len(used_sky)
    st["sky130 analoggym rows not matched to a repo circuit"] = sum(len(v) for v in sky.values()) - len(used_sky)
    W.close(st)


# --------------------------------------------------------------------------------------------------------- T1 sky130
# spec §10: amplifier rows only. Labels that name an amplifier; AnalogToBi's chapter labels (feedback, noise,
# frequency_response, stability_compensation, output_stage, nanometer_design, nonlinearity_mismatch, ...) and every
# LDO row (measured with the op-amp AC bench, a label defect) are out.
AMP_LABELS = {"operational_amplifier", "cmos_amplifier", "cmos_opamp", "differential_amplifier",
              "fully_differential_opamp", "high_perf_opamp", "single_stage_amplifier", "single_transistor_amplifier",
              "transconductance_amplifier", "current_mirror_amplifier"}
LDO_LABELS = set()
OCB_BO_PREFIX = "ocb_sky130_301"  # Ckt-Bench-301: 50,000 BO-curated graphs, a biased sample (spec §10)


def build_sky130(ctx):
    """One problem per amplifier / LDO base circuit (AnalogToBi, OCB): design0 = the default-sizing row's netlist under
    that row's ngspice test bench (testbench_spice ships with the row, so its metrics are that design's reading under
    that bench). The release has no specifications: limits need achievable-performance samples under the problem's
    fixed bench (solver workstream), so constraint limits stay empty here. Every converged row goes to the archive."""
    import pyarrow.parquet as pq
    meta = ctx.src("sky130")
    W = Writer(ctx, "sky130", "T1")
    st = collections.Counter()
    by = collections.defaultdict(list)
    for split in ("train", "validation", "test", "failed"):
        t = pq.read_table(ctx.raw("sky130", "with_testbench", "%s-00000-of-00001.parquet" % split))
        for r in t.to_pylist():
            r["_hf_split"] = split
            sp = json.loads(r["sim_params"])
            tb = sp.get("testbench")
            if r["source_dataset"] == "analoggym":
                continue  # AnalogGym's circuits: built with their own specs in build_analoggym
            if tb not in ("OpampTestbench", "LdoTestbench"):
                st["rows skipped: test bench %s (not an amplifier/LDO family)" % tb] += 1
                continue
            lab = r["topology"]
            if not ((tb == "OpampTestbench" and lab in AMP_LABELS) or (tb == "LdoTestbench" and lab in LDO_LABELS)):
                st["rows skipped: label %s under %s" % (lab, tb)] += 1
                continue
            r["_sp"] = sp
            by[r["base_circuit_id"]].append(r)
    for bid in sorted(by):
        rows = by[bid]
        conv = [r for r in rows if r["converged"]]
        nj = json.loads(rows[0]["netlist_json"])
        devs = NL.from_netlist_json(nj)
        sig, counts = NL.topology_signature(devs)
        gid = "T1:sig:" + sig
        for r in conv:
            W.archive({"group_id": gid, "source": "sky130", "row_id": r["circuit_id"], "base": bid,
                       "label": r["topology"], "source_dataset": r["source_dataset"],
                       "sample_bias": ("OCB Ckt-Bench-301 BO-curated (biased sample)"
                                       if bid.startswith(OCB_BO_PREFIX) else None),
                       "design": {"netlist_json": json.loads(r["netlist_json"]), "sweep": r["_sp"].get("sweep")},
                       "condition": {"testbench": r["_sp"].get("testbench"), "vdd": r["_sp"].get("vdd"),
                                     "sweep_test": (r["_sp"].get("sweep") or {}).get("test")},
                       "reading": json.loads(r["metrics"]), "provenance": "pphilip/analog-circuits-sky130 ngspice "
                       "row (testbench_spice in the with_testbench config)"})
        d0 = next((r for r in conv if not r["_sp"].get("sweep")), None) or (conv[0] if conv else None)
        if d0 is None:
            st["base circuits without a converged row"] += 1
            continue
        m0 = json.loads(d0["metrics"])
        tb = d0["_sp"]["testbench"]
        if tb == "OpampTestbench":
            if not (m0.get("dc_gain_dB", -1) > 0):
                st["base circuits skipped: default row not amplifying (dc_gain_dB <= 0)"] += 1
                continue
            obj = {"name": "power_W", "units": "W", "direction": "min"}
            cons = [{"name": "dc_gain_dB", "op": ">=", "limit": None, "units": "dB",
                     "limit_rule": "achievable-performance quantile under this bench (tightness knob)"},
                    {"name": "ugf_Hz", "op": ">=", "limit": None, "units": "Hz",
                     "limit_rule": "achievable-performance quantile under this bench (tightness knob)"},
                    {"name": "phase_margin_deg", "op": ">=", "limit": None, "units": "deg",
                     "limit_rule": "fixed per family (not set in spec_v1)"}]
            kind = "amp"
        else:
            obj = {"name": "power_W", "units": "W", "direction": "min"}
            cons = [{"name": "psrr_dc_dB", "op": "<=", "limit": None, "units": "dB",
                     "limit_rule": "achievable-performance quantile under this bench (tightness knob)"},
                    {"name": "vout_dc_V", "op": "within", "limit": None, "units": "V",
                     "limit_rule": "regulation band around the nominal output (not in the release)"}]
            kind = "ldo"
        tbs = d0.get("testbench_spice") or ""
        brief = ("DESIGN BRIEF  %s sizing  (%s %s, %s)\n"
                 "Technology: SkyWater SKY130 (open_pdks), tt corner, VDD %s V.\n"
                 "Circuit and test bench (ngspice):\n%s\n"
                 "Specifications:\n%s\n"
                 "Objective: minimize %s (%s) among designs that meet every specification.") % (
            "amplifier" if kind == "amp" else "LDO regulator", d0["source_dataset"], bid, d0["topology"],
            d0["_sp"].get("vdd"), tbs.strip(), fmt_constraints(cons), obj["name"], obj["units"])
        r = record(
            "T1", source_block(meta, d0["circuit_id"], "with_testbench/%s" % d0["_hf_split"],
                               {"base_circuit_id": bid, "source_dataset": d0["source_dataset"],
                                "hf_split": d0["_hf_split"], "label": d0["topology"],
                                "reported_reading0": m0}),
            bid, group_id=gid, group_keys=[gid, "T1:sky130:" + bid],
            solver={"name": "ngspice", "version": None,
                    "settings": {"pdk": "sky130 (open_pdks), tt", "testbench": "row testbench_spice (exact)",
                                 "testbench_spice": tbs, "vdd": d0["_sp"].get("vdd"),
                                 "sweep_test": (d0["_sp"].get("sweep") or {}).get("test")}},
            brief_text=brief, grammar_id=T1_GRAMMAR,
            design0={"format": "netlist_json", "netlist_json": nj, "sweep": d0["_sp"].get("sweep"), "pdk": "sky130"},
            reading0=None,
            reading0_missing="the release row is a reading of design0 under its own bench "
                             "(source.reported_reading0); reading0 is set once the T1 solver adopts that bench",
            objective=obj, constraints=cons, validity_envelope={"w_um_max": 500.0},
            missing={"constraints.limit": "the release carries no specifications; limits need achievable-performance "
                                          "samples under this bench (solver workstream)"},
            archive_ref={"file": "data/archives/T1/sky130.jsonl.gz", "group_id": gid, "base": bid},
            meta={"topology": d0["topology"], "kind": kind, "pdk": "sky130", "devices": counts,
                  "source_dataset": d0["source_dataset"]})
        W.add(r)
        st["records %s %s" % (d0["source_dataset"], kind)] += 1
    W.close(st)


# ------------------------------------------------------------------------------------------------------ T1 LOADBench
LB_ZIPS = ["OneStageOpAmps.zip", "TwoStageOpAmps.zip", "ThreeStageOpAmps.zip", "SymmetricalOpAmps.zip"]
LB_METRICS = ["dc_gain", "ft", "p", "phasemargin", "sr_neg", "sr_pos", "voffset", "icmr_min", "icmr_max", "vout_min",
              "vout_max", "area"]


def build_loadbench(ctx, quant=(0.2, 0.4, 0.6), n_repair=6, n_headroom=2, pm_min=60.0, early_gens=20):
    """LOADBench: per op-amp, every row of all_sims.csv and FinalPOFfull.csv is a measurement under one test bench
    (example_run/CombinedTestBench.cir). Problems per op-amp, for each tightness level q in quant:
      constraints dc_gain >= Pareto quantile q, ft >= Pareto quantile q, phasemargin >= 60 deg, LOADBench sizing
                  rules met (all_sims 'feasible')
      objective   p (supply power, W) min
      witnesses   Pareto points meeting the constraints: ordinary = median power, better = 5th-percentile power
      starts      n_repair generation-0 designs (the NSGA-II random population) violating a constraint, n_headroom
                  designs of generations 0..early_gens meeting them at a power above the ordinary witness's
    The Pareto front is FinalPOFfull.csv; 14 op-amps ship none, and their front is all_sims' last-generation
    non-dominated rows. TopologySelectionAndInverseSizingBenchmark.zip repeats 15 of these op-amps and is not read."""
    import csv
    import numpy as np
    meta = ctx.src("loadbench")
    W = Writer(ctx, "loadbench", "T1")
    st = collections.Counter()

    def fl(v):
        try:
            x = float(v)
            return x if math.isfinite(x) else None
        except (TypeError, ValueError):
            return None

    def metrics(r):
        return {k: fl(r.get(k)) for k in LB_METRICS}

    def design_of(r):
        return {k: fl(v) for k, v in r.items() if k.startswith("param_")}

    def meets(m, g, ft):
        return (m["dc_gain"] is not None and m["dc_gain"] >= g and m["ft"] is not None and m["ft"] >= ft
                and m["phasemargin"] is not None and m["phasemargin"] >= pm_min)

    for zname in LB_ZIPS:
        z = zipfile.ZipFile(ctx.raw("loadbench", zname))
        names = set(z.namelist())
        tops = sorted({i.filename.split("/")[0] for i in z.infolist() if "/" in i.filename})
        for top in tops:
            need = [top + "/example_run/CombinedTestBench.cir", top + "/example_run/params.cir",
                    top + "/param_match.txt", top + "/all_sims.zip"]
            if any(n not in names for n in need):
                st["op-amps skipped: example_run, param_match or all_sims missing"] += 1
                continue
            tb = z.read(need[0]).decode("utf-8", "replace")
            params_cir = z.read(need[1]).decode("utf-8", "replace")
            pmatch = z.read(need[2]).decode("utf-8", "replace")
            subs = [s for s in re.findall(r"^\.subckt\s+(\S+)", tb, re.M | re.I) if not s.lower().startswith("tb_")]
            dut = subs[0] if subs else None
            sub = re.search(r"^\.subckt\s+%s\b.*?^\.ends\s+%s\b" % (re.escape(dut), re.escape(dut)), tb,
                            re.S | re.M | re.I) if dut else None
            if not sub:
                st["op-amps skipped: op-amp subcircuit not found in CombinedTestBench.cir"] += 1
                continue
            subtext = sub.group(0)
            sig, counts = NL.topology_signature(NL.parse_spice(subtext, top_subckt=dut))
            gid = "T1:sig:" + sig
            conds = {k: v for k, v in re.findall(r"^\.param\s+(\w+)\s*=\s*(\S+)", tb, re.M | re.I)}
            has_pof = (top + "/FinalPOFfull.csv") in names
            pof_rows = (list(csv.DictReader(io.TextIOWrapper(z.open(top + "/FinalPOFfull.csv"), "utf-8")))
                        if has_pof else None)
            inner = zipfile.ZipFile(z.open(top + "/all_sims.zip"))
            f = io.TextIOWrapper(inner.open("all_sims.csv"), "utf-8")
            rd = csv.reader(f)
            hdr = next(rd)
            i_nd = hdr.index("nondominated") if "nondominated" in hdr else None
            gen0, early, cur_gen, cur_nd = [], [], None, []
            for row in rd:
                g = int(row[0])
                if g <= early_gens:
                    d = dict(zip(hdr, row))
                    (gen0 if g == 0 else early).append(d)
                elif has_pof:
                    break
                if not has_pof:
                    if g != cur_gen:
                        cur_gen, cur_nd = g, []
                    if i_nd is not None and row[i_nd].strip() == "True":
                        cur_nd.append(dict(zip(hdr, row)))
            f.close()
            if not has_pof:
                pof_rows = [r for r in cur_nd if str(r.get("feasible")).strip() == "True"]
                st["op-amps without FinalPOFfull.csv (front = all_sims last generation, non-dominated and "
                   "sizing-rule feasible)"] += 1
                if not pof_rows:
                    st["op-amps skipped: no FinalPOFfull.csv and no sizing-rule-feasible design in the last "
                       "generation"] += 1
                    continue
            P = [metrics(r) for r in pof_rows]
            gains = np.array([p["dc_gain"] for p in P if p["dc_gain"] is not None])
            fts = np.array([p["ft"] for p in P if p["ft"] is not None])
            if len(gains) < 10 or len(fts) < 10:
                st["op-amps skipped: fewer than 10 Pareto points"] += 1
                continue
            pool = gen0 + early
            M = [metrics(r) for r in pool]
            sz = [str(r.get("feasible")).strip() == "True" for r in pool]
            n0 = len(gen0)
            st["op-amps"] += 1
            front_src = "FinalPOFfull.csv" if has_pof else "all_sims.csv last generation (nondominated)"
            for qi, q in enumerate(quant):
                g, ft = float(np.quantile(gains, q)), float(np.quantile(fts, q))
                ok = [i for i, m in enumerate(P) if meets(m, g, ft) and m["p"] is not None]
                if len(ok) < 2:
                    st["specs skipped: fewer than 2 Pareto points meet them"] += 1
                    continue
                ok.sort(key=lambda i: P[i]["p"])
                ordinary, better = ok[len(ok) // 2], ok[max(0, int(0.05 * (len(ok) - 1)))]
                rep = [i for i in range(n0) if not (meets(M[i], g, ft) and sz[i])]
                head = [i for i in range(len(pool)) if meets(M[i], g, ft) and sz[i] and M[i]["p"] is not None
                        and M[i]["p"] > P[ordinary]["p"]]
                rng = np.random.default_rng(int(sha1("loadbench|%s|%d" % (top, qi))[:8], 16))
                picks = [("repair", "pool", int(i)) for i in rng.permutation(rep)[:n_repair]] + \
                        [("headroom", "pool", int(i)) for i in rng.permutation(head)[:n_headroom]]
                if len(head) < n_headroom:
                    # too few in the early generations: Pareto points meeting the spec at a power above the
                    # ordinary witness's (feasible starts with headroom), never the witnesses themselves
                    hp = [j for j in ok if P[j]["p"] > P[ordinary]["p"] and j not in (ordinary, better)]
                    picks += [("headroom", "pareto", int(j)) for j in rng.permutation(hp)[:n_headroom - len(head)]]
                    st["specs whose headroom starts include Pareto points"] += 1
                cons = [{"name": "dc_gain_dB", "op": ">=", "limit": round(g, 4), "units": "dB"},
                        {"name": "ft_Hz", "op": ">=", "limit": round(ft, 1), "units": "Hz"},
                        {"name": "phase_margin_deg", "op": ">=", "limit": pm_min, "units": "deg"},
                        {"name": "sizing_rules", "op": "==", "limit": True, "units": None,
                         "note": "LOADBench structural sizing rules (all_sims 'feasible')"}]
                obj = {"name": "power_W", "units": "W", "direction": "min"}

                def wit(i):
                    return {"design": design_of(pof_rows[i]), "reading": P[i],
                            "row_id": "%s/%s#%d" % (top, front_src, i),
                            "provenance": "LOADBench Pareto point (same test bench)"}
                for k, (kind, src, i) in enumerate(picks):
                    rr = pool[i] if src == "pool" else pof_rows[i]
                    m0 = M[i] if src == "pool" else P[i]
                    sz0 = sz[i] if src == "pool" else True
                    rid = ("%s/all_sims.csv#gen%s.%s" % (top, rr.get("generation"), rr.get("point_index"))
                           if src == "pool" else "%s/%s#%d" % (top, front_src, i))
                    brief = ("DESIGN BRIEF  op-amp sizing  (LOADBench %s)\n"
                             "Technology: SkyWater SKY130 (LOADBench reduced_sky130_combined), tt; %s.\n"
                             "Circuit (ngspice subcircuit):\n%s\n"
                             "Matched devices:\n%s\n"
                             "Specifications:\n%s\n"
                             "Objective: minimize power_W (W) among designs that meet every specification.") % (
                        top, ", ".join("%s = %s" % kv for kv in conds.items()), subtext.strip(), pmatch.strip(),
                        fmt_constraints(cons))
                    r = record(
                        "T1", source_block(meta, rid, zname,
                                           {"reported_reading0": m0, "reported_sizing_rules": sz0}),
                        "%s/q%d/%d" % (top, qi, k), group_id=gid, group_keys=[gid, "T1:loadbench:" + top],
                        generator={"name": GEN_NAME, "version": GEN_VERSION, "seed": "loadbench|%s|%d" % (top, qi),
                                   "rule": "gain, ft >= Pareto quantile %.1f; PM >= %g; repair starts generation 0, "
                                           "headroom starts generations 0-%d" % (q, pm_min, early_gens)},
                        solver={"name": "ngspice", "version": None,
                                "settings": {"pdk": "LOADBench reduced_sky130_combined (Zenodo 21759759), tt",
                                             "testbench": "%s/example_run/CombinedTestBench.cir" % top,
                                             "extractor": "%s/example_run/standalone_tb_extract.py" % top,
                                             "conditions": conds}},
                        brief_text=brief, grammar_id=T1_GRAMMAR,
                        design0={"format": "loadbench_params", "topology": top, "subckt": dut,
                                 "params": design_of(rr), "params_template": params_cir, "param_match": pmatch,
                                 "pdk": "sky130"},
                        reading0=None,
                        reading0_missing="the source row is a reading of design0 under this bench "
                                         "(source.reported_reading0); reading0 is set once the T1 solver adopts it",
                        objective=obj, constraints=cons,
                        validity_envelope={"source": "LOADBench NSGA-II parameter ranges (not published per "
                                                     "parameter; observed ranges in all_sims)"},
                        witnesses_private={"ordinary": wit(ordinary), "better": wit(better),
                                           "solver_match": "LOADBench bench; ngspice version pending the T1 build"},
                        archive_ref={"zip": "data/raw/loadbench/%s" % zname, "all_sims": top + "/all_sims.zip",
                                     "pareto": front_src, "group_id": gid},
                        meta={"topology": top, "stages_zip": zname, "start_kind": kind, "start_from": src,
                              "spec_index": qi,
                              "devices": counts, "pareto_points": len(P), "front_source": front_src})
                    W.add(r)
                    st["records " + kind] += 1
            st["pareto points read"] += len(P)
    W.close(st)


# -------------------------------------------------------------------------------------------------------- T2 helpers
def geom_signature(x, y, n=11, q=0.004):
    """Rounded thickness / camber at n stations (x/c in (0,1)): equal signatures = the same shape within q chord."""
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    i = int(np.argmin(x))
    xu, yu = x[: i + 1][::-1], y[: i + 1][::-1]
    xl, yl = x[i:], y[i:]
    if np.mean(yu) < np.mean(yl):
        xu, yu, xl, yl = xl, yl, xu, yu
    c = x.max() - x.min()
    s = x.min() + c * np.linspace(0.05, 0.95, n)
    ou, ol = np.argsort(xu), np.argsort(xl)
    yu_s = np.interp(s, xu[ou], yu[ou]) / c
    yl_s = np.interp(s, xl[ol], yl[ol]) / c
    t = np.round((yu_s - yl_s) / q).astype(int)
    m = np.round(((yu_s + yl_s) / 2) / q).astype(int)
    return sha1(",".join(map(str, t)) + "|" + ",".join(map(str, m)))[:20], float((yu_s - yl_s).max())


def t2_brief(title, cond, cons, obj, design_note):
    return ("DESIGN BRIEF  airfoil shaping  (%s)\n"
            "Flow condition: %s\n"
            "Solver: XFOIL (viscous), conditions above.\n"
            "%s\n"
            "Specifications:\n%s\n"
            "Objective: minimize %s among shapes that meet every specification.") % (
        title, ", ".join("%s %s" % kv for kv in cond.items()), design_note, fmt_constraints(cons), obj["name"])


# ----------------------------------------------------------------------------------------------------------- RAE2822
RAE_COND = {"mach": 0.4, "reynolds": 6.5e6, "alpha_deg": 0.0}


def build_rae2822(ctx, n_specs=8, n_starts=128):
    """The archive: 16,385 XFOIL configurations (baseline + Sobol), one condition. Problems: n_specs lift targets
    (cl of valid configurations at fixed quantiles) x n_starts starts (valid configurations, alternating repair and
    headroom starts), thickness >= the baseline's. Witnesses from the archive (same condition): ordinary = the
    median-cd configuration meeting the specification, better = the 5th-percentile-cd one."""
    import numpy as np
    import scipy.io
    meta = ctx.src("rae2822")
    W = Writer(ctx, "rae2822", "T2")
    st = collections.Counter()
    z = zipfile.ZipFile(ctx.raw("rae2822", "pme-benchmark-airfoil.zip"))
    D = scipy.io.loadmat(io.BytesIO(z.read("pme-benchmark-airfoil/database.mat")))["database"]
    X, Y, V = D[0:129], D[129:258], D[258:278]
    # metadata.txt labels row 408 Cl and row 409 Cd; the values say the two are swapped (baseline row 408 = 0.00799,
    # row 409 = 0.2146; row 408 spans 0..0.015 like a drag coefficient, row 409 takes 1,637 negative values like a lift
    # coefficient at alpha 0), so row 408 is read as Cd and row 409 as Cl.
    CD, CL, CM = D[407], D[408], D[409]
    n = D.shape[1]
    geo_ok = np.isfinite(X).all(0) & np.isfinite(Y).all(0)
    ok = geo_ok & np.isfinite(CL) & np.isfinite(CD) & (CD > 0)
    st["configurations"] = n
    st["converged (finite coefficients and geometry)"] = int((geo_ok & np.isfinite(CL) & np.isfinite(CD)).sum())
    st["valid (converged and cd > 0)"] = int(ok.sum())
    st["note"] = "rows 408/409 read as Cd/Cl (published labels Cl/Cd look swapped)"
    tmax = np.array([geom_signature(X[:, j], Y[:, j])[1] if geo_ok[j] else np.nan for j in range(n)])
    gid = "T2:geom:rae2822"
    for j in range(n):
        W.archive({"group_id": gid, "source": "rae2822", "row_id": "col%05d" % (j + 1),
                   "design": ({"x": X[:, j].tolist(), "y": Y[:, j].tolist(), "basis20": V[:, j].tolist()}
                              if geo_ok[j] else {"basis20": V[:, j].tolist()}),
                   "condition": RAE_COND,
                   "reading": ({"cl": float(CL[j]), "cd": float(CD[j]), "cm": float(CM[j]),
                                "cp": D[278:407, j].tolist()} if ok[j] else
                               {"failure": "no converged XFOIL result" if not geo_ok[j] else "cd <= 0 in the source"}),
                   "provenance": "Zenodo 18958555 database.mat column %d (XFOIL; settings beyond M, Re, alpha not "
                                 "published; rows 408/409 read as Cd/Cl)" % (j + 1)})
    t0 = tmax[0]
    valid = np.where(ok)[0]
    rng = np.random.default_rng(int(sha1("rae2822-starts")[:8], 16))
    quant = np.linspace(0.30, 0.90, n_specs)
    cl_sorted = np.sort(CL[valid])
    for si, qv in enumerate(quant):
        clt = float(cl_sorted[int(qv * (len(cl_sorted) - 1))])
        meets = valid[(CL[valid] >= clt) & (tmax[valid] >= t0)]
        if len(meets) < 2:
            st["specs skipped: fewer than 2 archive configurations meet them"] += 1
            continue
        cds = CD[meets]
        o = meets[np.argsort(cds)]
        ordinary, better = o[len(o) // 2], o[max(0, int(0.05 * (len(o) - 1)))]
        repair = valid[(CL[valid] < clt) | (tmax[valid] < t0)]
        headroom = valid[(CL[valid] >= clt) & (tmax[valid] >= t0) & (CD[valid] > CD[ordinary])]
        picks = []
        rr, hh = rng.permutation(repair), rng.permutation(headroom)
        for k in range(n_starts):
            src = rr if (k % 2 == 0 and len(rr)) or not len(hh) else hh
            if not len(src):
                break
            picks.append(int(src[(k // 2) % len(src)]))
        cons = [{"name": "cl", "op": ">=", "limit": clt, "units": "-"},
                {"name": "max_thickness_c", "op": ">=", "limit": float(t0), "units": "chord"}]
        obj = {"name": "cd", "units": "-", "direction": "min"}

        def wit(j):
            return {"design": {"x": X[:, j].tolist(), "y": Y[:, j].tolist()},
                    "reading": {"cl": float(CL[j]), "cd": float(CD[j]), "cm": float(CM[j])},
                    "row_id": "col%05d" % (j + 1), "provenance": "archive (source XFOIL)"}
        for k, j in enumerate(picks):
            start_kind = "repair" if (CL[j] < clt or tmax[j] < t0) else "headroom"
            brief = t2_brief("RAE2822 family, spec %d" % si, RAE_COND, cons, obj,
                             "Initial shape: 129-point coordinates (design0); edits act on the T2 shape "
                             "parametrization.")
            r = record("T2", source_block(meta, "col%05d" % (j + 1), "pme-benchmark-airfoil/database.mat",
                                          {"reported_reading0": {"cl": float(CL[j]), "cd": float(CD[j]),
                                                                 "cm": float(CM[j])}}),
                       "s%02d_%03d" % (si, k), group_id=gid, group_keys=[gid],
                       generator={"name": GEN_NAME, "version": GEN_VERSION, "seed": "rae2822-starts",
                                  "rule": "cl target = valid-archive cl quantile %.2f; thickness >= baseline" % qv},
                       solver={"name": "xfoil", "version": None, "settings": dict(RAE_COND, mode="fixed_alpha")},
                       brief_text=brief, grammar_id=T2_GRAMMAR,
                       design0={"format": "coords", "x": X[:, j].tolist(), "y": Y[:, j].tolist(),
                                "alpha_deg": 0.0, "basis20": V[:, j].tolist()},
                       objective=obj, constraints=cons,
                       validity_envelope={"source_design_space": "20 basis-function weights in [0, 1] on the "
                                                                 "RAE2822 baseline", "geometry": "closed, "
                                                                 "non-self-intersecting"},
                       witnesses_private={"ordinary": wit(ordinary), "better": wit(better),
                                          "solver_match": "source XFOIL settings beyond M, Re, alpha unpublished"},
                       archive_ref={"file": "data/archives/T2/rae2822.jsonl.gz", "group_id": gid},
                       meta={"start_kind": start_kind, "spec_index": si})
            W.add(r)
            st["records " + start_kind] += 1
    W.close(st)


# -------------------------------------------------------------------------------------------------------- airfoil_v0
def build_airfoil_v0(ctx):
    import pyarrow.parquet as pq
    meta = ctx.src("airfoil_v0")
    W = Writer(ctx, "airfoil_v0", "T2")
    st = collections.Counter()
    for split in ("train", "val", "test"):
        t = pq.read_table(ctx.raw("airfoil_v0", "data", "%s-00000-of-00001.parquet" % split)).to_pylist()
        for i, r in enumerate(t):
            d0, opt = r["initial_design"], r["optimal_design"]
            x, y = d0["coords"][0], d0["coords"][1]
            g, tmax = geom_signature(x, y)
            gid = "T2:geom:" + g
            cond = {"mach": r["mach"], "reynolds": r["reynolds"]}
            cons = [{"name": "cl", "op": ">=", "limit": r["cl_target"], "units": "-"},
                    {"name": "area_ratio", "op": ">=", "limit": r["area_ratio_min"], "units": "area/area0"}]
            obj = {"name": "cd", "units": "-", "direction": "min"}
            brief = t2_brief("EngiBench airfoil_v0 %s row %d" % (split, i), cond, cons, obj,
                             "Initial shape: coordinates and angle of attack %.3f deg (design0); area0 = %.6f." % (
                                 d0["angle_of_attack"], r["area_initial"]))
            rec = record("T2", source_block(meta, "%s/%d" % (split, i), "data/%s-00000-of-00001.parquet" % split,
                                            {"reported": {"cd": r["cd"], "cl": r["cl"], "area_ratio": r["area_ratio"],
                                                          "of": "optimal_design (EngiBench airfoil solver, not XFOIL)"}}),
                         "%s_%04d" % (split, i), group_id=gid, group_keys=[gid],
                         solver={"name": "xfoil", "version": None, "settings": dict(cond, mode="alpha_is_design")},
                         brief_text=brief, grammar_id=T2_GRAMMAR,
                         design0={"format": "coords", "x": x, "y": y, "alpha_deg": d0["angle_of_attack"],
                                  "area0": r["area_initial"]},
                         objective=obj, constraints=cons,
                         validity_envelope={"geometry": "closed, non-self-intersecting"},
                         witnesses_private={"ordinary": None, "better": None,
                                            "candidate_design": {"x": opt["coords"][0], "y": opt["coords"][1],
                                                                 "alpha_deg": opt["angle_of_attack"],
                                                                 "note": "EngiBench optimum; needs an XFOIL reading"}},
                         witness_missing="the release's optimum was evaluated by EngiBench's airfoil solver, not "
                                         "XFOIL; it is a candidate design that needs an XFOIL reading",
                         missing={"grammar.alpha": "airfoil_v0 treats the angle of attack as a design variable; "
                                                   "T2's verbs in spec_v1 have no angle verb"},
                         meta={"hf_split": split, "max_thickness_c": tmax})
            W.add(rec)
            st["records " + split] += 1
    W.close(st)


# ---------------------------------------------------------------------------------------------------------- AirfRANS
NU_AIR = 1.56e-5  # m^2/s, AirfRANS' kinematic viscosity (chord 1 m)


AIRFRANS_NACA = None


def naca_coords(ctx, params, nb_samples=128):
    """The AirfRANS release's own generator (naca_generator.py at the pinned commit, saved under
    data/raw/airfrans/code; sha256 5cb14cba...), so design0 is the source's geometry: closed TE, cosine spacing,
    upper TE -> LE -> lower TE, 2*nb_samples+1 points."""
    global AIRFRANS_NACA
    if AIRFRANS_NACA is None:
        import importlib.util
        p = ctx.raw("airfrans", "code", "naca_generator.py")
        spec = importlib.util.spec_from_file_location("airfrans_naca_generator", p)
        AIRFRANS_NACA = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(AIRFRANS_NACA)
    pos = AIRFRANS_NACA.naca_generator(tuple(params), nb_samples=nb_samples, verbose=False)
    return pos[:, 0].tolist(), pos[:, 1].tolist()


def build_airfrans(ctx):
    """AirfRANS cases (OpenFOAM RANS): only the geometry (NACA parameters) and condition (inflow speed, angle) are
    used, re-evaluated in XFOIL. Problem: minimize cd at the case's Re and angle, cl >= cl(design0) and max thickness
    >= 0.9 x design0's (design0 is a feasible start with headroom). Both limits are relative to reading0."""
    meta = ctx.src("airfrans")
    W = Writer(ctx, "airfrans", "T2")
    st = collections.Counter()
    z = zipfile.ZipFile(ctx.raw("airfrans", "Dataset.zip"))
    names = sorted({m.split("/")[1] for m in z.namelist() if m.count("/") >= 2 and "airFoil2D" in m})
    man = None
    for m in z.namelist():
        if m.endswith("manifest.json"):
            man = json.loads(z.read(m))
            break
    split_of = {}
    if man:
        for k, v in man.items():
            for nm in v:
                split_of.setdefault(nm, []).append(k)
    for nm in names:
        parts = nm.split("_")
        vals = [float(v) for v in parts[2:]]
        uinf, aoa, pr = vals[0], vals[1], vals[2:]
        if len(pr) not in (3, 4):
            st["cases skipped: unreadable name"] += 1
            continue
        x, y = naca_coords(ctx, pr)
        g, tmax = geom_signature(x, y)
        gid = "T2:geom:" + g
        re_ = uinf * 1.0 / NU_AIR
        cond = {"reynolds": round(re_, 1), "mach": 0.0, "alpha_deg": aoa}
        cons = [{"name": "cl", "op": ">=", "limit": None, "units": "-", "limit_rule": "cl(design0) under XFOIL"},
                {"name": "max_thickness_c", "op": ">=", "limit": round(0.9 * tmax, 6), "units": "chord"}]
        obj = {"name": "cd", "units": "-", "direction": "min"}
        series = "NACA 4-digit (m, p, t)" if len(pr) == 3 else "NACA 5-digit (L, P, Q, t)"
        brief = t2_brief("AirfRANS case %s" % nm, cond, cons, obj,
                         "Initial shape: %s %s, 129 cosine-spaced points (design0)." % (
                             series, ", ".join("%g" % v for v in pr)))
        r = record("T2", source_block(meta, nm, "Dataset.zip:%s" % nm,
                                      {"airfrans_splits": split_of.get(nm, []), "inflow_m_s": uinf}),
                   nm, group_id=gid, group_keys=[gid],
                   solver={"name": "xfoil", "version": None, "settings": dict(cond, mode="fixed_alpha")},
                   brief_text=brief, grammar_id=T2_GRAMMAR,
                   design0={"format": "coords", "x": x, "y": y, "alpha_deg": aoa, "naca": pr, "series": series},
                   objective=obj, constraints=cons,
                   validity_envelope={"geometry": "closed, non-self-intersecting"},
                   missing={"constraints.cl.limit": "cl(design0) under XFOIL (needs reading0)"},
                   meta={"max_thickness_c": tmax, "series": series})
        W.add(r)
        st["records " + series] += 1
    st["manifest found"] = bool(man)
    W.close(st)


# --------------------------------------------------------------------------------------------- heldout_sim EngiBench
def build_engibench(ctx):
    import numpy as np
    import pyarrow.parquet as pq
    st = collections.Counter()
    out_dir = os.path.join(ctx.data, "heldout_sim", "records")
    os.makedirs(out_dir, exist_ok=True)
    W = Writer(ctx, "engibench", "heldout_sim")
    for src, prob in (("engibench_beams2d", "Beams2D"), ("engibench_heat2d", "HeatConduction2D")):
        meta = ctx.src(src)
        for split in ("train", "val", "test"):
            t = pq.read_table(ctx.raw(src, "data", "%s-00000-of-00001.parquet" % split)).to_pylist()
            for i, r in enumerate(t):
                opt = r.pop("optimal_design")
                c = r.pop("c")
                hist = r.pop("optimization_history", None)
                cond = dict(r)
                shape = list(np.asarray(opt).shape)
                vf = cond.get("volfrac", cond.get("volume"))
                cons = [{"name": "volume_fraction", "op": "<=", "limit": vf, "units": "-"}]
                obj = {"name": "compliance" if prob == "Beams2D" else "thermal_compliance", "units": "-",
                       "direction": "min"}
                brief = ("DESIGN BRIEF  %s (EngiBench)\nConditions: %s\nDesign: density field %s in [0, 1].\n"
                         "Specifications:\n%s\nObjective: minimize %s.") % (
                    prob, ", ".join("%s %s" % kv for kv in cond.items()), "x".join(map(str, shape)),
                    fmt_constraints(cons), obj["name"])
                rec = record("heldout_sim", source_block(meta, "%s/%d" % (split, i),
                                                         "data/%s-00000-of-00001.parquet" % split),
                             "%s_%s_%04d" % (prob, split, i), group_id="heldout_sim:" + prob,
                             group_keys=["heldout_sim:" + prob],
                             solver={"name": "engibench." + prob, "version": None, "settings": cond},
                             brief_text=brief, grammar_id=None,
                             design0={"format": "density_field", "shape": shape, "init": "uniform volume fraction",
                                      "value": vf},
                             objective=obj, constraints=cons, validity_envelope={"density": [0.0, 1.0]},
                             witnesses_private={"ordinary": None,
                                                "better": {"design_ref": {"file": "data/heldout_sim/raw/%s/data/"
                                                                                  "%s-00000-of-00001.parquet" % (
                                                                                      src, split),
                                                                          "row": i, "column": "optimal_design"},
                                                           "reading": {obj["name"]: c},
                                                           "provenance": "EngiBench release optimum (same simulator)"}},
                             witness_missing="ordinary witness: not in the release (needs the EngiBench solver)",
                             missing={"grammar_id": "spec_v1 defines no native edit verbs for the held-out "
                                                    "simulators"},
                             meta={"engibench_problem": prob, "hf_split": split,
                                   "history_len": len(hist) if hist else None})
                W.add(rec)
                st["records %s %s" % (prob, split)] += 1
    W.close(st)


# ------------------------------------------------------------------------------------------------- groups and splits
# spec §10 (repairs after the independent attack, 12-02) as applied to the staged records
S10_EXCLUDED = {"airfoil_v0": "spec §10: CC BY-NC-SA; Mach 0.4-0.9 transonic, outside XFOIL's validity; EngiBench's "
                              "own data"}
S10_SUPPORT = {"rae2822": "spec §10: one airfoil at one condition; witnesses and failure prior only "
                          "(pool: data/archives/T2/rae2822.jsonl.gz), not problems",
               "airfrans": "spec §10: condition ranges only (records/T2_airfrans_conditions.jsonl.gz), not problems"}
CONVENTION = {"slic": "PTM-Spectre-syntax", "analoggym": "SKY130-ngspice", "sky130": "SKY130-ngspice",
              "loadbench": "SKY130-ngspice", "rae2822": "XFOIL", "airfrans": "XFOIL (source solver: OpenFOAM RANS)",
              "airfoil_v0": "XFOIL (source solver: EngiBench airfoil)", "engibench_beams2d": "EngiBench",
              "engibench_heat2d": "EngiBench"}
NGSPICE_PIN = "44.2"  # spec §10: LOADBench's tested version, pinned for the SKY130-ngspice convention


def s10_drop(r):
    """None if the record stays a problem under spec §10, else the reason it is not one."""
    src = r["source"]["name"]
    if src in S10_EXCLUDED:
        return "excluded: " + S10_EXCLUDED[src]
    if src in S10_SUPPORT:
        return "support only: " + S10_SUPPORT[src]
    if src == "sky130":
        if r["meta"].get("kind") != "amp":
            return "sky130 LDO row (op-amp AC bench, label defect; spec §10)"
        if r["source"].get("label") not in AMP_LABELS:
            return "sky130 non-amplifier label %s (spec §10)" % r["source"].get("label")
    return None


def source_group(r):
    src = r["source"]["name"]
    if src == "slic":
        return "slic:" + str(r["source"].get("cohort"))
    if src == "sky130":
        sd = r["source"].get("source_dataset")
        if sd == "ocb":
            return "sky130:ocb_301_bo" if r["source"].get("base_circuit_id", "").startswith(OCB_BO_PREFIX) \
                else "sky130:ocb_101"
        return "sky130:" + str(sd)
    if src == "loadbench":
        return "loadbench:" + r["meta"]["stages_zip"].replace("OpAmps.zip", "").lower()
    return src


def s10_finish(r):
    """source_group, convention, pinned solver version and the OCB BO flag on a kept record (key order kept)."""
    out = collections.OrderedDict()
    for k, v in r.items():
        out[k] = v
        if k == "group_id":
            out["source_group"] = source_group(r)
        if k == "solver":
            out["convention"] = CONVENTION.get(r["source"]["name"])
    if out["convention"] == "SKY130-ngspice":
        out["solver"] = dict(out["solver"], version=NGSPICE_PIN)
    if r["source"]["name"] == "sky130" and r["source"].get("base_circuit_id", "").startswith(OCB_BO_PREFIX):
        out["meta"] = dict(out["meta"], sample_bias="OCB Ckt-Bench-301: BO-curated graphs, a biased sample (spec §10)")
    return out


def s10_airfrans_conditions(ctx):
    """AirfRANS as condition ranges (spec §10): one line per case (Re, angle, inflow, NACA parameters, AirfRANS
    split membership) and the ranges, for the T2 generator."""
    p = os.path.join(ctx.data, "records", "stage", "airfrans.jsonl.gz")
    if not os.path.exists(p):
        return None
    rows = []
    for l in gzip.open(p, "rt", encoding="utf-8"):
        r = json.loads(l)
        s = r["solver"]["settings"]
        rows.append({"case": r["source"]["row_id"], "reynolds": s["reynolds"], "alpha_deg": s["alpha_deg"],
                     "mach": s["mach"], "inflow_m_s": r["source"].get("inflow_m_s"),
                     "naca": r["design0"]["naca"], "series": r["design0"]["series"],
                     "max_thickness_c": r["meta"]["max_thickness_c"],
                     "airfrans_splits": r["source"].get("airfrans_splits")})
    out = os.path.join(ctx.data, "records", "T2_airfrans_conditions.jsonl.gz")
    with gzip.open(out + ".tmp", "wt", encoding="utf-8") as fo:
        for x in rows:
            fo.write(jdump(x) + "\n")
    os.replace(out + ".tmp", out)

    def rng(k):
        v = [x[k] for x in rows]
        return [min(v), max(v)]
    return {"file": out, "cases": len(rows), "reynolds": rng("reynolds"), "alpha_deg": rng("alpha_deg"),
            "inflow_m_s": rng("inflow_m_s"), "max_thickness_c": rng("max_thickness_c"),
            "series": dict(collections.Counter(x["series"] for x in rows)),
            "note": "AirfRANS is incompressible RANS (OpenFOAM); mach 0 in XFOIL"}


def s10_filter_sky130_archive(ctx):
    """The sky130 archive under spec §10: op-amp-bench rows of OCB circuits and of AnalogToBi circuits kept as
    problems; LDO and non-amplifier rows out; BO rows flagged. The previous file is kept as sky130.pre_s10.jsonl.gz."""
    p = os.path.join(ctx.data, "archives", "T1", "sky130.jsonl.gz")
    stage = os.path.join(ctx.data, "records", "stage", "sky130.jsonl.gz")
    if not (os.path.exists(p) and os.path.exists(stage)):
        return None
    keep_bases = set()
    for l in gzip.open(stage, "rt", encoding="utf-8"):
        r = json.loads(l)
        if s10_drop(r) is None:
            keep_bases.add(r["source"]["base_circuit_id"])
    old = p.replace(".jsonl.gz", ".pre_s10.jsonl.gz")
    if not os.path.exists(old):
        os.replace(p, old)
    c = collections.Counter()
    with gzip.open(p + ".tmp", "wt", encoding="utf-8") as fo:
        for l in gzip.open(old, "rt", encoding="utf-8"):
            a = json.loads(l)
            b = a["base"]
            ok = a["condition"].get("testbench") == "OpampTestbench" and (
                b.startswith("ocb_") or b in keep_bases or a.get("label") in AMP_LABELS)
            if not ok:
                c["rows dropped"] += 1
                continue
            if b.startswith(OCB_BO_PREFIX):
                a["sample_bias"] = "OCB Ckt-Bench-301: BO-curated graphs, a biased sample (spec §10)"
            fo.write(jdump(a) + "\n")
            c["rows kept"] += 1
    os.replace(p + ".tmp", p)
    return dict(c)


def assign(ctx):
    stage = os.path.join(ctx.data, "records", "stage")
    files = sorted(glob.glob(os.path.join(stage, "*.jsonl.gz")))
    dropped = collections.defaultdict(collections.Counter)

    def staged():
        """Kept records (spec §10) from every stage file; the others are counted in 'dropped'."""
        for fpath in files:
            for l in gzip.open(fpath, "rt", encoding="utf-8"):
                r = json.loads(l)
                why = s10_drop(r)
                if why is None:
                    yield r
                elif not counting_done[0]:
                    dropped[r["source"]["name"]][why] += 1
        counting_done[0] = True
    counting_done = [False]
    airfrans_cond = s10_airfrans_conditions(ctx)
    arch = s10_filter_sky130_archive(ctx)
    # union-find over group keys: records sharing any key are one group
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    for r in staged():
        ks = r["group_keys"] or [r["group_id"]]
        for k in ks[1:]:
            union(ks[0], k)
        find(ks[0])
    slic = json.load(open(os.path.join(stage, "slic_topologies.json"))) if os.path.exists(
        os.path.join(stage, "slic_topologies.json")) else {}
    ood_keys = {find("T1:sig:" + v["signature"]) for v in slic.values() if v["held_out"]}
    ood_keys |= {find("T1:slic:" + t) for t, v in slic.items() if v["held_out"]}
    gsize = collections.Counter()
    gfam, gsrc, slic_id = {}, collections.defaultdict(set), set()
    for r in staged():
        g = find((r["group_keys"] or [r["group_id"]])[0])
        gsize[g] += 1
        gfam[g] = r["family"]
        gsrc[g].add(r["source"]["name"])
        if r["source"]["name"] == "slic":
            slic_id.add(g)
    split = {}
    for fam in sorted(set(gfam.values())):
        gs = sorted([g for g in gsize if gfam[g] == fam], key=lambda g: sha1(SPLIT_SALT + g))
        if fam == "heldout_sim":
            for g in gs:
                split[g] = "heldout_sim"
            continue
        forced_h = [g for g in gs if g in ood_keys]
        forced_t = [g for g in gs if g in slic_id and g not in ood_keys]
        free = [g for g in gs if g not in forced_h and g not in forced_t]
        n_rec = sum(gsize[g] for g in gs)
        cap = {"heldout_problem": FRAC_HELDOUT * n_rec, "dev": FRAC_DEV * n_rec}
        used = {"heldout_problem": sum(gsize[g] for g in forced_h), "dev": 0}
        for g in forced_h:
            split[g] = "heldout_problem"
        for g in forced_t:
            split[g] = "train"
        # whole groups, in hash order, fill heldout_problem then dev up to their record share; a group that would
        # overshoot the share is skipped (so one large group cannot become a whole split); the rest are train
        for g in free:
            for s in ("heldout_problem", "dev"):
                if used[s] + gsize[g] <= cap[s]:
                    split[g] = s
                    used[s] += gsize[g]
                    break
            else:
                split[g] = "train"
    fams = sorted(set(gfam.values()))
    allouts = {"T1": os.path.join(ctx.data, "records", "T1.jsonl.gz"),
               "T2": os.path.join(ctx.data, "records", "T2.jsonl.gz"),
               "heldout_sim": os.path.join(ctx.data, "heldout_sim", "records", "engibench.jsonl.gz")}
    sup = os.path.join(ctx.data, "records", "superseded_pre_s10")
    for k, v in allouts.items():  # a family with no problems left (T2 under spec §10) keeps no stale file
        if k not in fams and os.path.exists(v):
            os.makedirs(sup, exist_ok=True)
            os.replace(v, os.path.join(sup, os.path.basename(v)))
    outs = {k: v for k, v in allouts.items() if k in fams}
    fo = {k: gzip.open(v + ".tmp", "wt", encoding="utf-8") for k, v in outs.items()}
    slic_untagged = 0
    counts = collections.defaultdict(collections.Counter)
    groups = collections.defaultdict(collections.Counter)
    miss = collections.defaultdict(collections.Counter)
    sgc = collections.defaultdict(collections.Counter)
    seen_ids = set()
    for r in staged():
        g = find((r["group_keys"] or [r["group_id"]])[0])
        if r["problem_id"] in seen_ids:
            raise SystemExit("duplicate problem_id %s" % r["problem_id"])
        seen_ids.add(r["problem_id"])
        r["group_id"] = g
        r["split"] = split[g]
        if r["source"]["name"] == "slic" and "__train__" not in r["source"]["row_id"]:
            slic_untagged += 1
        r = s10_finish(r)
        fo[r["family"]].write(jdump(r) + "\n")
        counts[r["family"]][(r["source"]["name"], r["split"])] += 1
        sgc[r["family"]][(r["source_group"], r["split"])] += 1
        for k in r["missing"]:
            miss[r["source"]["name"]][k] += 1
        miss[r["source"]["name"]]["_records"] += 1
    for k, f in fo.items():
        f.close()
        os.replace(outs[k] + ".tmp", outs[k])
    for g, s in split.items():
        groups[gfam[g]][s] += 1
    cross = {g: sorted(v) for g, v in gsrc.items() if len(v) > 1}
    summ = {"records": {f: {"%s|%s" % k: v for k, v in sorted(c.items())} for f, c in counts.items()},
            "groups_by_split": {f: dict(c) for f, c in groups.items()},
            "groups_spanning_sources": cross,
            "missing_fields_by_source": {s: dict(c) for s, c in miss.items()},
            "records_by_source_group": {f: {"%s|%s" % k: v for k, v in sorted(c.items())} for f, c in sgc.items()},
            "not_problems_under_spec_s10": {s: dict(c) for s, c in dropped.items()},
            "t2_airfrans_conditions": airfrans_cond,
            "sky130_archive_s10": arch,
            "slic_records_without_train_tag": slic_untagged,
            "conventions": CONVENTION, "ngspice_pin": NGSPICE_PIN,
            "slic_ood_groups_held_out": sorted(ood_keys & set(split)),
            "slic_ood_groups_with_records": sorted(g for g in ood_keys if gsize.get(g)),
            "split_rule": "per family, whole groups in sha1(%r + group_id) order fill heldout_problem then dev up to "
                          "%.2f / %.2f of the family's records (a group that would overshoot is skipped), the rest "
                          "train; SLIC in-distribution groups train; SLIC OOD-matching groups heldout_problem"
                          % (SPLIT_SALT, FRAC_HELDOUT, FRAC_DEV),
            "files": outs}
    json.dump(summ, open(os.path.join(ctx.data, "records", "SUMMARY.json"), "w"), indent=1, ensure_ascii=False)
    for s, c in sorted(dropped.items()):
        print("not problems under spec §10, %s: %s" % (s, dict(c)))
    for f, c in sgc.items():
        print("[%s by source_group] %s" % (f, {"%s|%s" % k: v for k, v in sorted(c.items())}))
    print("SLIC records without the __train__ tag: %d" % slic_untagged)
    print("AirfRANS condition table: %s" % airfrans_cond)
    print("sky130 archive under spec §10: %s" % arch)
    for f, c in counts.items():
        print("[%s]" % f)
        for (s, sp), v in sorted(c.items()):
            print("   %-18s %-16s %7d" % (s, sp, v))
        print("   groups by split: %s" % dict(groups[f]))
    for s, c in sorted(miss.items()):
        print("missing in %s (of %d records): %s" % (s, c["_records"], {k: v for k, v in sorted(c.items())
                                                                         if k != "_records"}))
    print("groups spanning sources: %d %s" % (len(cross), list(cross.items())[:10]))
    print("SLIC OOD groups that have records here (all heldout_problem): %s" % summ["slic_ood_groups_with_records"])
    print("ASSIGN_DONE")


BUILDERS = {"slic": build_slic, "analoggym": build_analoggym, "sky130": build_sky130, "loadbench": build_loadbench,
            "rae2822": build_rae2822, "airfoil_v0": build_airfoil_v0, "airfrans": build_airfrans,
            "engibench": build_engibench}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/project/community/wxu2/dopt")
    ap.add_argument("--assign", action="store_true")
    ap.add_argument("sources", nargs="*")
    a = ap.parse_args()
    ctx = Ctx(a.root)
    for s in a.sources:
        BUILDERS[s](ctx)
    if a.assign:
        assign(ctx)


if __name__ == "__main__":
    main()

"""Read-only: device counts and graph signatures without the bias source; what the stored Pareto points reach against
the T1pub bench window; SLIC goals; per-family seconds. Uses the ingest's own netlist readers."""
import collections
import csv
import glob
import gzip
import json
import os
import statistics as st
import sys

D = "/trace/scratch/biosimmlab/wxu2/dopt"
sys.path.insert(0, sys.argv[1])
import netlists as NL
C = collections.Counter
HELD = ["Fan_SMC", "Peng_ACBC", "Peng_IAC", "Sau_CFCC"]
AG = "/trace/home/wxu2/dopt/data/src/AnalogGym/AnalogGym/Amplifier/spice_netlist"
T13 = ["Alfio_RAFFC", "Fan_SMC", "HoiLee_AFFC", "Leung_DFCFC1", "Leung_DFCFC2", "Leung_NMCF", "Leung_NMCNR", "Peng_ACBC",
       "Peng_IAC", "Qu2017_AZC", "Ramos_PFC", "Sau_CFCC", "Yan_AZ"]


def cnt(devs):
    c = C(t for t, _ in devs)
    return tuple(c.get(k, 0) for k in ("nmos", "pmos", "cap", "res", "isrc"))


def sig(devs):
    return NL.topology_signature([d for d in devs if d[0] != "isrc"])[0]


ag = {}
for a in T13:
    dv = NL.parse_spice(open(os.path.join(AG, a + "_Pin_3")).read())
    ag[a] = (cnt(dv), sig(dv), NL.topology_signature(dv)[0])
print("T1PUB (nmos, pmos, cap, res, isrc)")
for a, (c, s, s0) in ag.items():
    print("  %-13s %s %s %s" % (a, "HELD" if a in HELD else "train", c, s))
bys = collections.defaultdict(list)
for a, (c, s, s0) in ag.items():
    bys[s].append(a)
print("  equal graphs inside T1pub:", [v for v in bys.values() if len(v) > 1])

print("LOADBENCH")
fam = {}
rows = []
for f in sorted(glob.glob(D + "/data/loadbench_tb/*OpAmps/*/example_run/CombinedTestBench.cir")):
    p = f.split("/")
    zf, top = p[-4], p[-3]
    txt = open(f).read()
    import re
    subs = [s for s in re.findall(r"^\.subckt\s+(\S+)", txt, re.M | re.I) if not s.lower().startswith("tb_")]
    dv = NL.parse_spice(txt, top_subckt=subs[0])
    c, s = cnt(dv), sig(dv)
    inp = C(t for t, pins in dv for r, n in pins if r == "G" and n in ("in1", "in2"))
    same = [a for a, v in ag.items() if v[1] == s]
    samec = [a for a, v in ag.items() if v[0][:4] == c[:4]]
    pof = "%s/inv/lb_release/%s/%s/FinalPOFfull.csv" % (D, zf, top)
    q = []
    if os.path.exists(pof) and os.path.getsize(pof):
        q = [{k: float(v) if v not in ("", None) else float("nan") for k, v in r.items()} for r in csv.DictReader(open(pof))]
    rows.append((zf, top, c, inp, same, samec, q))
for zf in ("OneStageOpAmps", "SymmetricalOpAmps", "TwoStageOpAmps", "ThreeStageOpAmps"):
    R = [r for r in rows if r[0] == zf]
    F = [r for r in R if len(r[6]) > 10]
    mos = [r[2][0] + r[2][1] for r in R]
    print(zf, "topologies", len(R), "MOS %d-%d" % (min(mos), max(mos)), "caps", dict(C(r[2][2] for r in R)), "res",
          dict(C(r[2][3] for r in R)))
    print("  input devices", dict(C(tuple(sorted(r[3])) for r in R)))
    print("  same graph as a T1pub circuit", [(r[1], r[4]) for r in R if r[4]], "same device counts", [(r[1], r[5]) for r in R if r[5]])
    f = {"gain>100": lambda x: x["dc_gain"] > 100, "PM45-90": lambda x: 45 <= x["phasemargin"] <= 90,
         "icmr covers .3-.5": lambda x: x["icmr_min"] <= .3 and x["icmr_max"] >= .5,
         "all three": lambda x: x["dc_gain"] > 100 and 45 <= x["phasemargin"] <= 90 and x["icmr_min"] <= .3 and x["icmr_max"] >= .5,
         "|vos|<.5mV": lambda x: abs(x["voffset"]) < 5e-4,
         "L in .15-1": lambda x: all(v <= 1 for k, v in x.items() if k.startswith("param_l")),
         "W<=1000": lambda x: all(v <= 1000 for k, v in x.items() if k.startswith("param_w"))}
    n = sum(len(r[6]) for r in F)
    for k, g in f.items():
        h = [sum(1 for x in r[6] if g(x)) for r in F]
        print("  %-18s points %6d of %d   topologies with one %d of %d" % (k, sum(h), n, sum(1 for v in h if v), len(F)))
    for t in (("pmos",), ("nmos",), ("nmos", "pmos")):
        G = [r for r in F if tuple(sorted(r[3])) == t]
        if G:
            print("   input", t, "topologies", len(G), "with a Pareto point covering .3-.5 V:",
                  sum(1 for r in G if any(f["icmr covers .3-.5"](x) for x in r[6])))
    print("  max gain per topology", sorted(round(max(x["dc_gain"] for x in r[6]), 1) for r in F))

print("SECONDS loadbench")
sec = json.load(open(D + "/data/records/T1_filled_loadbench.solve_seconds.json"))
print(type(sec).__name__, list(sec.items())[:1] if isinstance(sec, dict) else sec[:3])
g = collections.defaultdict(list)
for line in gzip.open(D + "/data/records/T1_filled_loadbench.jsonl.gz", "rt"):
    r = json.loads(line)
    v = (r.get("reading0") or {}).get("solver_seconds")
    if v is not None:
        g[r["source_group"]].append(v)
for k, v in sorted(g.items()):
    v.sort()
    print("  %-22s n %d median %.2f mean %.2f p90 %.2f max %.2f" % (k, len(v), st.median(v), st.mean(v), v[int(.9 * len(v))], v[-1]))

print("SLIC")
gl, sc, vals, sv = C(), C(), collections.defaultdict(list), {}
for line in gzip.open(D + "/data/records/T1.jsonl.gz", "rt"):
    r = json.loads(line)
    if r["source"]["name"] != "slic":
        continue
    gl[(r["source"]["cohort"], r["source"].get("goal_level"))] += 1
    sc[(r["source"]["cohort"], r["source"].get("start_class"))] += 1
    for c in r["constraints"]:
        vals[c["name"] + c["op"]].append(c["limit"])
    t = r["design0"]["topology"]
    if t not in sv:
        dv = NL.parse_spectre(r["design0"]["netlist"])
        sv[t] = (cnt(dv), sig(dv))
print("  goal level", dict(gl))
print("  start class", dict(sc))
for k, v in vals.items():
    v.sort()
    print("  %-22s min %g median %g max %g distinct %d" % (k, v[0], st.median(v), v[-1], len(set(v))))
for t, (c, s) in sorted(sv.items()):
    print("  %-75s %s same graph %s same counts %s" % (t, c, [a for a, v in ag.items() if v[1] == s], [a for a, v in ag.items() if v[0][:4] == c[:4]]))
lbs = {}
fl = C()
for line in gzip.open(D + "/data/records/T1_filled_slic_sweep6k.jsonl.gz", "rt"):
    r = json.loads(line)
    w = r.get("witnesses_private") or {}
    ok = bool(w.get("ordinary")) and bool(w.get("better"))
    fl[(r["source"]["cohort"], ok, bool((r.get("reading0") or {}).get("feasible")))] += 1
    if ok:
        lbs.setdefault(r["design0"].get("topology") or (r.get("meta") or {}).get("topology"), C())["n"] += 1
print("  sweep6k (cohort, witness pair, start feasible)", dict(fl))
print("  topologies with a witness pair", len(lbs), "missing", sorted(set(sv) - set(lbs)))

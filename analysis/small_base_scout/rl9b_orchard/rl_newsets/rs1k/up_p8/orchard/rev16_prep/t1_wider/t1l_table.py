import json, collections, statistics as st
A = "/trace/scratch/biosimmlab/wxu2/dopt/rs16/t1l/adm/"
s = json.load(open(A + "summary.json"))
o = ["| topology | stage | free parameters | test points | admitted | left out |", "|---|---|---|---|---|---|"]
R = [json.loads(l) for l in open(A + "tasks.jsonl")]
S = {}
import glob
for f in glob.glob(A + "solve_*.jsonl"):
    for l in open(f):
        r = json.loads(l); S[(r["topology"], r["split"], r["row"])] = r
import csv
fp = {}
for t, v in s["topologies"].items():
    o.append("| %s | %s | %d | %d | %d | %s |" % (t.replace("StageOpAmp_SimpleOpAmp", " "), "two" if v["stage"].startswith("Two") else "three", v["parameters"], v["test_rows"], v["admitted"], "; ".join("%s %d" % (k, n) for k, n in v["left_out"].items()) or "-"))
open(A + "table.md", "w").write("\n".join(o) + "\n")
print(json.dumps({k: v for k, v in s.items() if k != "topologies"}, indent=0))
adm = [r for r in R if r["admitted"]]
print("distinct start rows", len({(r["topology"], r["start_row"]) for r in adm}), "of", len(adm))
print("zero targets", collections.Counter(k for r in adm for k, v in r["targets"].items() if v == 0))
print("target sign", {k: (min(r["targets"][k] for r in adm), max(r["targets"][k] for r in adm)) for k in adm[0]["targets"]})
one = [r for r in adm if len(r["missed"]) == 1]
print("missed once", collections.Counter(r["missed"][0] for r in one))
rel = collections.defaultdict(list)
for r in adm:
    for k in r["missed"]:
        t, v = r["targets"][k], r["start_values"][k]
        if t: rel[k].append(abs(v - t) / abs(t))
print("median relative miss", {k: round(st.median(v), 4) for k, v in rel.items()})
D = collections.defaultdict(list)
b = json.load(open(A + "box.json")); print("box", b["units"], b["all"])
for t, v in s["topologies"].items(): D[v["stage"]].append((v["admitted"], v["test_rows"]))
print({k: (len(v), sum(a for a, _ in v), min(a for a, _ in v), max(a for a, _ in v), sum(a == 0 for a, _ in v)) for k, v in D.items()})
# archive agreement of the point's own reading
REL = "/trace/scratch/biosimmlab/wxu2/dopt/inv/lb_release/"
K = {"dc_gain": "dc_gain", "ft": "ft", "p": "P", "phasemargin": "phaseMargin", "sr_neg": "SR_neg", "sr_pos": "SR_pos", "voffset": "Voffset", "icmr_min": "icmr_min", "icmr_max": "icmr_max", "vout_min": "vout_min", "vout_max": "vout_max", "area": "area"}
n = collections.Counter(); bad = collections.Counter(); allok = 0; tot = 0
for t, v in s["topologies"].items():
    for i, row in enumerate(csv.DictReader(open(REL + v["stage"] + "/" + t + "/FinalPOFtest.csv"))):
        x = S[(t, "test", i)]
        if not x["perf"]: continue
        tot += 1; g = True
        for c, k in K.items():
            a, y = float(row[c]), x["perf"].get(k)
            n[c] += 1
            if y is None or abs(y - a) > 1e-3 * max(abs(a), 1e-30): bad[c] += 1; g = False
        allok += g
print("own reading vs archive: all 12 within 1e-3:", allok, "of", tot, dict(bad))
print("start misses nothing / passed", collections.Counter(len(r["passed_over"]) for r in adm))

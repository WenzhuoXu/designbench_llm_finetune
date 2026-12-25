import csv, json, re, collections
R = "/trace/scratch/biosimmlab/wxu2/dopt/inv/lb_release/"; A = "/trace/scratch/biosimmlab/wxu2/dopt/rs16/t1l/adm/"
T = "/trace/scratch/biosimmlab/wxu2/dopt/data/loadbench_tb/"
D = {"dc_gain": 1, "ft": 1, "p": -1, "phasemargin": 1, "sr_neg": -1, "sr_pos": 1, "voffset": -1, "icmr_min": -1, "icmr_max": 1, "vout_min": -1, "vout_max": 1, "area": -1}
s = json.load(open(A + "summary.json"))["topologies"]
n = dom = 0; per = {}
free = {}
for t, v in s.items():
    d = R + v["stage"] + "/" + t + "/"
    rows = [[float(r[k]) * D[k] for k in D] for f in ("test", "train") for r in csv.DictReader(open(d + "FinalPOF%s.csv" % f))]
    te = sum(1 for _ in csv.DictReader(open(d + "FinalPOFtest.csv")))
    c = 0
    for i in range(te):
        a = rows[i]
        c += any(j != i and all(y >= x for x, y in zip(a, b)) and b != a for j, b in enumerate(rows))
    n += te; dom += c; per[t] = c
    k = collections.Counter()
    for l in open(T + v["stage"] + "/" + t + "/example_run/params.cir"):
        m = re.match(r"\s*\.param\s+(param_\w+)\s*=\s*(\S+)", l)
        if m:
            try: float(m.group(2)); ok = True
            except ValueError: ok = m.group(2).lower() == "error"
            if ok: k["C" if m.group(1).startswith("param_c") else m.group(1)[6].upper()] += 1
    free[t] = k
print("test points", n, "with another stored front point no worse on all 12 lines (release values)", dom, {t: c for t, c in per.items() if c})
w = [k["W"] + k["L"] + k["C"] for k in free.values()]
print("free W+L+C per topology", min(w), sorted(w)[len(w) // 2], max(w), {t[6:]: dict(k) for t, k in list(free.items())[:4]})

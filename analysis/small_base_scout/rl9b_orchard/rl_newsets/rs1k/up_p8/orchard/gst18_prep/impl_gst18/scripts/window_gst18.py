"""gst18 (= window_tlc17.py; the series is the design-0 chains): the window W of the stop rule, once, from the series' own first 24 bins (STAGE17_ORDER.md "Length"; the rule that gave W 24).

  W = max(24, ceil((1.5 sqrt(2) sigma / (.0014 u sqrt(n)))^(2/3)))   counted in bins; sigma = sd over the chains that ended in those 24 bins of w(c_feas) q,
                                                                      n = chains ended per bin, u = updates per bin over them (an update that ends no
                                                                      chain adds no bin); .0014 an update = the slope the rule was set for
  python window_gst18.py RUN_DIR     prints W, exit 0; exit 1 with the count while the series is shorter than 24 bins
"""
import json
import math
import os
import sys

SERIES_FROM = 41                                 # trainer_gst18.py
run = sys.argv[1]
out = os.path.join(run, "WINDOW.json")
if os.path.exists(out):
    print(json.load(open(out))["W"])
    sys.exit(0)
last = {}
p = os.path.join(run, "progress.jsonl")
for line in open(p) if os.path.exists(p) else []:
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if r.get("mode") == "gpg_gst18":
        last[int(r["step"])] = r
xs = [last[k] for k in sorted(last) if last[k].get("progress") is not None][:24]
if len(xs) < 24:
    print(f"{len(last)} updates, {len(xs)} bins of the series (it starts at update 41; window fixed at 24 bins)")
    sys.exit(1)
v = [float(x) for r in xs for x in r["chain_values"]]
m = sum(v) / len(v)
sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
n = len(v) / len(xs)
u = (int(xs[-1]["step"]) - SERIES_FROM + 1) / len(xs)
W = max(24, math.ceil((1.5 * math.sqrt(2.0) * sd / (0.0014 * u * math.sqrt(n))) ** (2.0 / 3.0)))
json.dump({"W": W, "sd_chain": sd, "chains_per_bin": n, "updates_per_bin": u, "chains": len(v), "steps": [int(r["step"]) for r in xs]}, open(out + ".tmp", "w"))
os.replace(out + ".tmp", out)
print(W)

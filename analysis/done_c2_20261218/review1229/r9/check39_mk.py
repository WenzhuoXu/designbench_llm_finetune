#!/usr/bin/env python3
"""check39_mk.py OUTDIR : fake inputs for an ext30_39.sh check. Builds OUTDIR/tables/T4_40_<line>.json (40 boards x seeds 0-2)
from the stored present-10 tables by relabelling copies onto the 30 extension board ids, OUTDIR/data/T4_40.jsonl,
OUTDIR/zl3/READY, and the NINEB_DONE / READ_DONE markers. Check data only; nothing real is read for results."""
import json, os, sys
D = "/storage/wxu/done_c2"
out = sys.argv[1]
os.makedirs(out + "/tables", exist_ok=True); os.makedirs(out + "/data", exist_ok=True)
os.makedirs(out + "/zl3", exist_ok=True); os.makedirs(out + "/logs", exist_ok=True)
ext = [json.loads(l)["problem_id"] for l in open(D + "/rev1229/ext30/data/T4ext30.jsonl") if l.strip()]
p10 = [json.loads(l)["problem_id"] for l in open(D + "/data/T4.jsonl") if l.strip()]
for ln, f in (("fcr1g17", "tables/T4_fcr1g17.json"), ("cs3", "tables/T4_cs3.json"), ("base27b", "tables/T4_27b.json")):
    eps = [e for e in json.load(open(D + "/" + f))["episodes"] if int(e["seed"]) <= 2]
    by = {(e["problem_id"], int(e["seed"])): e for e in eps}
    new = list(eps)
    for i, b in enumerate(ext):
        for s in range(3):
            e = dict(by[(p10[i % 10], s)]); e["problem_id"] = b; new.append(e)
    assert len(new) == 120
    json.dump({"episodes": new}, open("%s/tables/T4_40_%s.json" % (out, ln), "w"))
with open(out + "/data/T4_40.jsonl", "w") as w:
    w.write(open(D + "/data/T4.jsonl").read()); w.write(open(D + "/rev1229/ext30/data/T4ext30.jsonl").read())
open(out + "/zl3/READY", "w").write("fcr1g17 m 90\ncs3 m 90\n")
open(out + "/NINEB_DONE", "w").close(); open(out + "/READ_DONE", "w").close()
print("ok")

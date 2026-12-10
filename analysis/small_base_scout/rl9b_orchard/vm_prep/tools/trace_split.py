"""Hand a block of remaining rl T1 prover units to trace (12-10). Run on Orchard with the bundle python:
    trace_split.py <n_units> <n_check> <out_dir>
Picks n_units rl T1 units that have no ok result and no claim, the middle of the remaining list in run order (the shard chains
reach it last), plus n_check units already done (their Orchard result lines kept for an exact comparison). Writes into out_dir:
logs/<sha1(key)>.jsonl copies, work_trace.jsonl and work_check.jsonl with paths relative to out_dir, check_orchard.jsonl, and
units.txt (keys). Then claims every handed-over unit on Orchard (run/claims/<sha1(key)> with an mtime two days ahead, content
"trace"), so Orchard jobs skip them; deleting those claim files hands them back."""
import glob
import hashlib
import json
import os
import shutil
import sys
import time
import zlib

W = "/project/community/wxu2/dopt_b1_9b/vm_data/prover"
n_units, n_check, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
items = [json.loads(l) for l in open(W + "/work.jsonl")]
t1 = [x for x in items if x["kind"] == "rl" and x["family"] == "T1"]
t1.sort(key=lambda x: (zlib.crc32(x["group"].encode()), x["key"]))
ok = {}
for f in glob.glob(W + "/run/prover_*.jsonl"):
    for l in open(f):
        try:
            o = json.loads(l)
        except Exception:
            continue
        if "err" not in o and o.get("key") not in ok:
            ok[o["key"]] = o
cdir = W + "/run/claims"
h = lambda k: hashlib.sha1(k.encode()).hexdigest()
free = [x for x in t1 if x["key"] not in ok and not os.path.exists(os.path.join(cdir, h(x["key"])))]
mid = max(0, len(free) // 2 - n_units // 2)
pick = free[mid:mid + n_units]
check = [x for x in t1 if x["key"] in ok][:: max(1, len(ok) // max(1, n_check))][:n_check]
os.makedirs(out + "/logs", exist_ok=True)
for name, sel in (("work_trace.jsonl", pick), ("work_check.jsonl", check)):
    with open(os.path.join(out, name), "w") as f:
        for x in sel:
            rel = "logs/" + h(x["key"]) + ".jsonl"
            shutil.copyfile(x["path"], os.path.join(out, rel))
            f.write(json.dumps(dict(x, path=rel)) + "\n")
with open(os.path.join(out, "check_orchard.jsonl"), "w") as f:
    for x in check:
        f.write(json.dumps(ok[x["key"]]) + "\n")
with open(os.path.join(out, "units.txt"), "w") as f:
    f.write("".join(x["key"] + "\n" for x in pick))
fut = time.time() + 2 * 86400
for x in pick:
    p = os.path.join(cdir, h(x["key"]))
    with open(p, "w") as f:
        f.write("trace\n")
    os.utime(p, (fut, fut))
print(f"free {len(free)}, handed to trace {len(pick)}, check {len(check)}, out {out}")

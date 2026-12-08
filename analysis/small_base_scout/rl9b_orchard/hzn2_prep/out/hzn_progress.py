"""hzn1 progress (login node, reads metas only): tasks finished by kind, end reasons, complete groups, FAILED lines.
  python3 hzn_progress.py RUN"""
import collections
import glob
import json
import os
import sys

run = sys.argv[1]
c = collections.Counter()
why = collections.Counter()
bdone = collections.Counter()
afail = set()
for p in glob.glob(os.path.join(run, "[AB]", "*.meta")):
    try:
        m = json.load(open(p))
    except Exception:
        c["unreadable"] += 1
        continue
    k = m.get("kind")
    if m.get("final_fail"):
        c[k + "_final_fail"] += 1
        if k == "A":
            afail.add(m["s"])
    elif m.get("end"):
        c[k + "_end"] += 1
        why[k + ":" + str(m.get("why"))] += 1
        if k == "B":
            bdone[m["s"]] += 1
    else:
        c[k + "_running"] += 1
groups = sum(1 for s, n in bdone.items() if n >= 12)
nf = 0
for p in glob.glob(os.path.join(run, "logs", "client_*.log")):
    nf += sum(1 for l in open(p, errors="replace") if l.startswith("FAILED"))
print(json.dumps({"tasks": dict(c), "why": dict(why), "groups_complete": groups, "A_final_fail_starts": sorted(afail),
                  "client_FAILED_lines": nf}))

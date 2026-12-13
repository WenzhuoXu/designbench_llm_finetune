"""Forced-close share of the 27B's T1pub replies on Orchard's units (coordinator 12-13: "report the forced-close share of
the 27B's T1pub replies on Orchard's units with the install report"). Reads every lab27/t1c/run/C/<sid>__g27_<j>.jsonl
(dopt.replay.read_log, as lab27_score.py), counts records with a reply and those whose reply has forced_close, by circuit
and phase (states_t1pub_v3.jsonl). Usage: fc_share.py X OUT.md"""
import collections
import glob
import json
import os
import sys

from dopt.replay import read_log

X, out = sys.argv[1], sys.argv[2]
S = {}
for l in open(os.path.join(X, "states_t1pub_v3.jsonl"), encoding="utf-8"):
    if l.strip():
        e = json.loads(l)
        S[e["sid"]] = (e["problem_id"].replace("T1pub_", ""), e["phase"])
n, fc, files = collections.Counter(), collections.Counter(), collections.Counter()
for p in sorted(glob.glob(os.path.join(X, "run", "C", "*__g27_*.jsonl"))):
    sid = os.path.basename(p).split("__g27_")[0]
    key = S.get(sid, ("?", "?"))
    files[key] += 1
    for r in read_log(p)[0]:
        rep = dict(r).get("reply")
        if not rep:
            continue
        n[key] += 1
        fc[key] += bool(rep.get("forced_close"))
L = ["# 27B T1pub replies on Orchard's units (lab27/t1c/run/C, g27): forced-close share", "",
     "| circuit | phase | unit files | replies | forced close | share |", "|---|---|---|---|---|---|"]
for k in sorted(n):
    L.append("| %s | %s | %d | %d | %d | %.3f |" % (k[0], k[1], files[k], n[k], fc[k], fc[k] / n[k]))
for ph in ("repair", "improve"):
    a = sum(v for k, v in n.items() if k[1] == ph); b = sum(v for k, v in fc.items() if k[1] == ph)
    if a:
        L.append("| all | %s | %d | %d | %d | %.3f |" % (ph, sum(v for k, v in files.items() if k[1] == ph), a, b, b / a))
A, Bc = sum(n.values()), sum(fc.values())
L.append("| all | all | %d | %d | %d | %.3f |" % (sum(files.values()), A, Bc, Bc / A if A else 0))
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))

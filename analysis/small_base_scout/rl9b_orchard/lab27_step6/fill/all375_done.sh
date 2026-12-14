#!/bin/bash
# Prints "MISSING n" = units of the 375 drawn states (states_t1pub_v3.jsonl) without a done marker and a C file in
# Orchard's run / run_drc or in drc's Drive copy (drc_t1c, pushed by drc every 30 min) - stage 85 step 0's condition,
# read from Drive directly so the extra-state collection stops as soon as the 375 are complete.
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; X=$L/t1c; F=$L/s6fill; D=gdrive:dopt_backup/lab27/drc_t1c
/usr/bin/rclone lsf $D/done > $F/.drive_done.txt 2>/dev/null || : > $F/.drive_done.txt
/usr/bin/rclone lsf $D/C > $F/.drive_C.txt 2>/dev/null || : > $F/.drive_C.txt
python3 - $X $F <<'EOF'
import json, os, sys
X, F = sys.argv[1:3]
dd = set(open(F + "/.drive_done.txt").read().split())
dc = set(open(F + "/.drive_C.txt").read().split())
miss = []
for l in open(X + "/states_t1pub_v3.jsonl", encoding="utf-8"):
    if not l.strip():
        continue
    e = json.loads(l)
    us = [("g27", j) for j in (0, 1)] + ([] if e.get("hzn1") else [("cs3", j) for j in (1, 2, 3)])
    for r, j in us:
        b = "%s__%s_%d" % (e["sid"], r, j)
        done = os.path.exists(X + "/run/done/" + b + ".json") or os.path.exists(X + "/run_drc/done/" + b + ".json") or b + ".json" in dd
        c = os.path.exists(X + "/run/C/" + b + ".jsonl") or os.path.exists(X + "/run_drc/C/" + b + ".jsonl") or b + ".jsonl" in dc
        if not (done and c):
            miss.append(b)
print("MISSING", len(miss), " ".join(miss[:12]))
EOF

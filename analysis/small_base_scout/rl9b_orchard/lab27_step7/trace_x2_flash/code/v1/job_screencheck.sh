#!/bin/bash
# Format vetting only (no result): the row builder's steps after S on the dry units. The dry states have one winning sample
# each, so S (both-rule) drops every row; here a COPY of the dry score dir gets U_cs3 set below every U_g27 (marked
# screen_check_only) so that the 12 rows of the winning samples go through P ... R5 unchanged. Also scans the stored
# cold-start Flash draws (flash9b) and the dry replies for DeepSeek special-token text.
set -uo pipefail
source /trace/scratch/biosimmlab/wxu2/dopt/flash_x2/v1/fx_env.sh
O=$W/dry; K=$O/screen_check; rm -rf $K; mkdir -p $K
cp $O/score/continuations.jsonl $O/score/rows_g27_win.jsonl $K/
$PY -c '
import json, sys
with open(sys.argv[2], "w", newline="\n") as f:
    for l in open(sys.argv[1]):
        r = json.loads(l); r["U_cs3"] = [min(r["U_g27"]) - 1.0] * 4; r["screen_check_only"] = True
        f.write(json.dumps(r) + "\n")' $O/score/states_scored.jsonl $K/states_scored.jsonl
cd $H
PYTHONPATH=$H:$W $PY $W/build_rows_t1c.py --score $K --states $O/states_dry.jsonl --out $K/t1c --tokenizer $M9 --p-rule held > $K/build_rows.log 2>&1
echo "builder rc=$?"; sed -n '/Rows after each step/,$p' $K/t1c/report.md; cat $K/t1c/drops.jsonl | cut -c1-300
$PY -c '
import glob, json, sys
bad = n = 0
marks = ("<｜", "｜>", "｜")
for p in sorted(glob.glob(sys.argv[1] + "/*.jsonl")):
    for l in open(p, encoding="utf-8"):
        if "\"draws\"" not in l:
            continue
        r = json.loads(l)
        for d in (r.get("reply") or {}).get("draws") or []:
            n += 1
            t = (d.get("reasoning") or "") + "\n" + (d.get("content") or "")
            bad += any(m in t for m in marks)
print("flash9b stored draws scanned", n, "with DeepSeek special-token text (fullwidth bar)", bad)
bad = n = 0
for p in sorted(glob.glob(sys.argv[2] + "/run/C/*.jsonl")):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        rep = r.get("reply") or {}
        if r.get("type") == "decision" and rep.get("api"):
            n += 1
            bad += any(m in (rep.get("reasoning") or "") + (rep.get("answer") or "") for m in marks)
print("dry replies scanned", n, "with it", bad)' $S/runs/harness/flash9b/teacher_dsv41f $O

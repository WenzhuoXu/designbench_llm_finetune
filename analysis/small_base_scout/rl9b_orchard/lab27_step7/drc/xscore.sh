#!/bin/bash
# Interim screen count of the extra T1pub states (coordinator 12-14 10:0x item 1: "rows that pass the screen so far"), CPU only.
# The extra states (orders 7000-7236, s6/split2/states_drc_split.k319.jsonl lines 83-319) whose five units are all done
# (2 x 27B, 3 x step-4; C files in run, or for step-4 units done on Orchard in run_orch pulled from
# gdrive:dopt_backup/lab27/orchard_t1c/C) -> t1c_yield.py prep (09:42 s_P) -> lab27_score.py (pool2) -> t1c_yield.py yield
# -> build_rows_t1c.py --p-rule held (s6up2 copy = step 6's builder; no --other-rows here: R5 against the step-6 rows runs
# in Orchard's stage 94). Outputs in s6/xscore/<stamp>.
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
S=$(date +%m%d_%H%M); O=$C/s6/xscore/$S; mkdir -p $O $C/run_orch/C
PF=$T/data/ord_0942/train.jsonl
echo "=== $(date '+%F %T') start $O"
/usr/bin/rclone copy gdrive:dopt_backup/lab27/orchard_t1c/C $C/run_orch/C --include 'T1pub_7[0-9][0-9][0-9]__cs3_*.jsonl' --transfers 8 -q
echo "run_orch C: $(ls $C/run_orch/C | wc -l)"
sed -n '83,319p' $C/s6/split2/states_drc_split.k319.jsonl > $O/states_x237.jsonl
$HPY -I -c '
import json, os, sys
C, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = k = 0
with open(out, "w", encoding="utf-8", newline="") as f:
    for l in open(src, encoding="utf-8"):
        e = json.loads(l); n += 1
        ok = True
        for u in ("g27_0", "g27_1", "cs3_1", "cs3_2", "cs3_3"):
            b = e["sid"] + "__" + u
            ok &= os.path.exists(os.path.join(C, "run", "done", b + ".json"))
            ok &= any(os.path.exists(os.path.join(C, r, "C", b + ".jsonl")) for r in ("run", "run_orch"))
        if ok:
            f.write(l); k += 1
print("extra states", n, "complete", k)' $C $O/states_x237.jsonl $O/states_xdone.jsonl
$HPY $C/t1c_yield.py prep $O/states_xdone.jsonl $PF 0 $O/states_score.jsonl > $O/prep.out
cd $H && PYTHONPATH=$H:/storage/wxu/lab27 $HPY /storage/wxu/lab27/lab27_score.py --states $O/states_score.jsonl --pool $C/pool2 \
  --runs $C/run,$C/run_orch --tokenizer $M9 --out $O --workers 6 > $O/score.log 2>&1 || { echo "ABORT: lab27_score.py ($(tail -2 $O/score.log))"; exit 3; }
$HPY $C/t1c_yield.py yield $O/states_score.jsonl $O/states_scored.jsonl > $O/yield.md
tail -3 $O/yield.md
cd $H && PYTHONPATH=$H:/storage/wxu/lab27 $HPY $C/s6up2/build_rows_t1c.py --score $O --states $O/states_score.jsonl --out $O/t1c \
  --tokenizer $M9 --p-rule held > $O/build_rows.log 2>&1 || { echo "ABORT: build_rows_t1c.py ($(tail -2 $O/build_rows.log))"; exit 4; }
echo "rows: $(wc -l < $O/t1c/rows_t1c.jsonl)"
echo "=== $(date '+%F %T') [xscore] $S: $(wc -l < $O/states_scored.jsonl) complete extra states scored; $(tail -1 $O/yield.md); rows $(wc -l < $O/t1c/rows_t1c.jsonl)" >> $C/LOG.txt
echo "=== $(date '+%F %T') end"

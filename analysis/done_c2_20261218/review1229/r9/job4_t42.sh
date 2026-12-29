#!/bin/bash
# Review 12-29 round 9, Task 9.5: task42.py over Job 4's four lines (fcr1g17, mpr1, cs3, base 27B) on the 24 T4 training boards,
# seeds 0-2, once the reading chain has written the tables after base 27B (labels frozen over all four lines).
# Problem file = data/T4train24_score.jsonl as chain_read.sh wrote it after base 27B; finishes = rev1229/job4/fin/T4 (chain).
# Aggregate rows: n = 4..7, start type, n x start type, on 24 boards and on the 15 boards with stored v4.2 labels.
# Usage (detached, CPU nice 19): bash job4_t42.sh
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code; J=$D/rev1229/job4; O=$D/rev1229/r9/job4_t42; LOG=$D/rev1229/r9/R9_LOG.txt
mkdir -p $O
log() { echo "$(date '+%F %T') [r9 9.5 task42] $*" | tee -a $LOG; }
log "waiting for $J/tables/read_after_base27b.md"
until [ -s $J/tables/read_after_base27b.md ] && grep -q "tables after base27b" $J/READ_LOG.txt; do sleep 120; done
source /storage/wxu/dopt/solvers/env.sh > /dev/null 2>&1; HPY=$DOPT_PY
cd $D
cp -p $J/data/T4train24_score.jsonl $O/T4train24_score_frozen.jsonl
cp -p $J/labels/labels_table.json $O/labels_table_frozen.json
log "frozen labels md5 $(md5sum < $O/labels_table_frozen.json | cut -c1-8); score file md5 $(md5sum < $O/T4train24_score_frozen.jsonl | cut -c1-8)"
GRP=$($HPY - $O/T4train24_score_frozen.jsonl $J/tables/read_after_base27b.json <<'EOF'
import json, sys, collections
R = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rd = json.load(open(sys.argv[2]))
st = rd.get("start_type") or {}
g = collections.OrderedDict()
for r in R:
    b = r["problem_id"].replace("T4_board_", ""); n = r["group_id"].rsplit("/", 1)[-1]
    lab = "job4_better" not in r.get("relabel", {})
    t = st.get(r["problem_id"], st.get(b))
    keys = [n] + (["start_" + t.replace(" ", "_"), n + "_x_" + t.replace(" ", "_")] if t else [])
    for k in keys:
        g.setdefault(k, []).append(b)
        if lab:
            g.setdefault(k + "_[15]", []).append(b)
    if lab:
        g.setdefault("labelled_15", []).append(b)
print(" ".join("%s=%s" % (k, ",".join(v)) for k, v in g.items()))
EOF
)
export BOARDS="$($HPY -c "import json; print(' '.join(json.loads(l)['problem_id'].replace('T4_board_', '') for l in open('$O/T4train24_score_frozen.jsonl') if l.strip()))")"
export T42_FIN="rev1229/job4/fin/T4/T4_board_%s/%s__T4_board_%s__*__s%d.json" T42_SEEDS="0 1 2"
export T42_TITLE="Task 4.2 counts, Job 4, 24 T4 training boards, seeds 0-2, labels frozen over four lines"
export T42_LINES="fcr1g17=rev1229/job4/meas_fcr1g17/runs/episodes_T4/fcr1_qwen35_9b_g17/T4_board_%s__s%d.jsonl=fcr1g17;mpr1=rev1229/job4/meas_mpr1/runs/episodes_T4/mpr1_qwen35_9b_s72/T4_board_%s__s%d.jsonl=mpr1;cs3=rev1229/job4/meas_cs3/runs/episodes_T4/cs3_qwen35_9b/T4_board_%s__s%d.jsonl=cs3;base27b=rev1229/job4/meas_base27b/runs/episodes_T4/base_qwen38/T4_board_%s__s%d.jsonl=base27b"
nice -n 19 env PYTHONPATH=code/pair3k:code:/storage/wxu/dopt/repo/harness $HPY $C/r9/task42.py $O/T4train24_score_frozen.jsonl $O/task42_job4 \
  > $O/task42_job4.log 2>&1 && nice -n 19 $HPY $C/r9/agg42.py $O/task42_job4.json $GRP > $O/agg42_job4.md 2>> $O/task42_job4.log
log "task42 Job 4 rc $? ($O/agg42_job4.md; groups: $(echo $GRP | wc -w))"
touch $O/DONE

#!/bin/bash
# Review 12-29 Task 4.3 on drc CPU: fetch the teacher (trace) and cs4 (Orchard) held-out episodes from Drive
# (rclone check), then per-problem dissection tables for T4, T2pub, T3 with rev_t43.py on the record files.
set -uo pipefail
D=/storage/wxu/done_c2
cd $D
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1
H=/storage/wxu/dopt/repo/harness
R=$D/rev1229
mkdir -p $R/tables
log() { echo "$(date '+%F %T') $*" | tee -a $R/RUN_LOG.txt; }
for x in teacher_dsv41f cs4_sft; do
  if [ ! -f $R/$x.ok ]; then
    /usr/bin/rclone copy gdrive:dopt_backup/xfer_rev1229/$x $R/$x || { log "ABORT copy $x"; exit 4; }
    /usr/bin/rclone check gdrive:dopt_backup/xfer_rev1229/$x $R/$x --one-way 2>&1 | tail -2 | tee -a $R/RUN_LOG.txt
    /usr/bin/rclone check gdrive:dopt_backup/xfer_rev1229/$x $R/$x --one-way >/dev/null 2>&1 || { log "ABORT check $x"; exit 5; }
    touch $R/$x.ok
  fi
done
for F in T4 T2pub T3; do
  log "$F sha256 $(sha256sum data/$F.jsonl | cut -c1-8)"
done
SE=seeds_ext
run() {  # FAM SEEDS TAG lines...
  local F=$1 S=$2 TAG=$3; shift 3
  PYTHONPATH=$D/code/pair3k:$D/code:$H $DOPT_PY $R/rev_t43.py --problems data/$F.jsonl --seeds $S "$@" \
      --out $R/tables/rev_${F}_${TAG} > $R/tables/rev_${F}_${TAG}.out 2>&1
  log "$F $S $TAG rc $?"
}
ALLPAIRS="--pair fcr1g17:cs3 --pair fcr1g17:base9b --pair base27b:fcr1g17 --pair teacher:fcr1g17 --pair cs4:cs3 --pair cs4:fcr1g17"
for F in T4 T2pub T3; do
  CS3=$SE/meas_cs3_$F/runs/sft/episodes_$F/cs3_qwen35_9b
  FCR=$SE/meas_fcr1g17_$F/runs/episodes_$F/fcr1_qwen35_9b_g17
  run $F 0-2 six --line base9b=meas_9b/runs/episodes_$F/base_qwen35_9b --line base27b=meas_27b/runs/episodes_$F/base_qwen38 \
      --line cs3=$CS3 --line fcr1g17=$FCR --line cs4=$R/cs4_sft/episodes_$F/cs4_qwen35_9b_ft1 \
      --line "teacher=$R/teacher_dsv41f/${F}_*__s{k}.jsonl" $ALLPAIRS
done
run T4 0-8 two --line cs3=$SE/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b --line fcr1g17=$SE/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17 --pair fcr1g17:cs3
for S in 0-5 3-5; do
  run T2pub $S two_$S --line cs3=$SE/meas_cs3_T2pub/runs/sft/episodes_T2pub/cs3_qwen35_9b --line fcr1g17=$SE/meas_fcr1g17_T2pub/runs/episodes_T2pub/fcr1_qwen35_9b_g17 --pair fcr1g17:cs3
done
run T3 0-20 two --line cs3=$SE/meas_cs3_T3/runs/sft/episodes_T3/cs3_qwen35_9b --line fcr1g17=$SE/meas_fcr1g17_T3/runs/episodes_T3/fcr1_qwen35_9b_g17 --pair fcr1g17:cs3
log END

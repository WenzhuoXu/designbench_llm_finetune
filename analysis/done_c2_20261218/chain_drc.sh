#!/bin/bash
# Dispatcher on drc for criterion 2: when the base 9B cell (PID $1) ends with all four families scored, start the base
# 27B cell on GPU 4 (the only RTX PRO 6000; GPUs 0-3 belong to other users and are never used) and, beside it on CPU,
# the T3 / T4 finishes of the 9B episodes; after the 27B cell, the T3 / T4 finishes of its episodes.
# Anything unexpected stops the chain with a line in chain.log; nothing is retried.
set -uo pipefail
P9=${1:?pid of run_base_drc.sh 9b}
D=/storage/wxu/done_c2; C=$D/code
log() { echo "$(date '+%F %T') $*" >> $D/chain.log; }
log "waiting for 9B pid $P9"
while kill -0 $P9 2>/dev/null; do sleep 60; done
for F in T1pub T2pub T3 T4; do
  [ -s $D/meas_9b/runs/score_$F.json ] || { log "STOP: 9B cell ended without score_$F.json; 27B not started"; exit 3; }
done
log "9B cell complete (four score files)"
bash $C/fin_drc.sh episodes 9b > $D/fin/logs/fin_9b.out 2>&1 &
FP=$!
for i in $(seq 1 20); do
  [ -z "$(nvidia-smi -i 4 --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 30
done
[ -z "$(nvidia-smi -i 4 --query-compute-apps=pid --format=csv,noheader)" ] || { log "STOP: GPU 4 still busy 10 min after the 9B; 27B not started"; wait $FP; exit 4; }
log "27B cell start on GPU 4"
CUDA_VISIBLE_DEVICES=4 bash $C/run_base_drc.sh 27b > $D/job_27b.out 2>&1
R=$?
log "27B cell rc $R"
wait $FP; log "9B T3/T4 finishes rc $? ($(tail -2 $D/fin/logs/fin_9b.out | tr '\n' ' '))"
[ $R -eq 0 ] || exit $R
bash $C/fin_drc.sh episodes 27b > $D/fin/logs/fin_27b.out 2>&1
log "27B T3/T4 finishes rc $? ($(tail -2 $D/fin/logs/fin_27b.out | tr '\n' ' '))"
log "CHAIN DONE"

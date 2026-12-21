#!/bin/bash
# resume_27b.sh : rerun of the base 27B cell after the 48 h wrapper limit stopped it (12-20 23:20). run_base_drc.sh resumes
# from the per-decision checkpoints (.partial) and skips finished episodes; GPU 4 only, as chain_drc.sh started it.
# After a complete cell, the T3/T4 finishes of its episodes, as chain_drc.sh's last step.
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code
log() { echo "$(date '+%F %T') $*" >> $D/chain.log; }
log "27B cell resume on GPU 4"
CUDA_VISIBLE_DEVICES=4 bash $C/run_base_drc.sh 27b >> $D/job_27b.out 2>&1
R=$?
log "27B cell rc $R"
[ $R -eq 0 ] || exit $R
bash $C/fin_drc.sh episodes 27b > $D/fin/logs/fin_27b.out 2>&1
log "27B T3/T4 finishes rc $? ($(tail -2 $D/fin/logs/fin_27b.out | tr '\n' ' '))"
log "CHAIN DONE"

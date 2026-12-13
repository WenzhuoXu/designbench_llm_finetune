#!/bin/bash
# T1pub collection driver on drc (coordinator 12-13 09:4x; `ordinary` in train.jsonl since 09:23): the step-4 siblings
# (cs3 role) on GPUs 0-3 (TP 4) and the 27B units on GPU 4 (after j3543 releases gpu4.lock) at the same time; when the
# 27B units are done and cs3 units are still unclaimed, a second cs3 server on GPU 4 shares them (units are claimed per
# file). STOP: run/STOP.
set -uo pipefail
C=/home/wxu/dopt_9b/t1pub/coll
log() { echo "=== $(date '+%F %T') [t1c chain2] $*" | tee -a $C/LOG.txt; }
n=$(wc -l < $C/states_t1pub.jsonl); NEED_cs3=$((3 * n)); NEED_g27=$((2 * n))
done_n() { ls $C/run/C 2>/dev/null | grep -c "__$1_[0-9]*\.jsonl$"; }
log "start: $n states; g27 $(done_n g27)/$NEED_g27, cs3 $(done_n cs3)/$NEED_cs3 done"
ROLE=cs3 GPUS=q bash $C/t1c_drc.sh & QP=$!
[ $(done_n g27) -lt $NEED_g27 ] && ROLE=g27 GPUS=4 bash $C/t1c_drc.sh
[ -e $C/run/STOP ] && { log "STOP"; wait $QP; exit 0; }
[ $(done_n cs3) -lt $NEED_cs3 ] && ROLE=cs3 GPUS=4 bash $C/t1c_drc.sh
wait $QP
log "end: g27 $(done_n g27)/$NEED_g27, cs3 $(done_n cs3)/$NEED_cs3 done"

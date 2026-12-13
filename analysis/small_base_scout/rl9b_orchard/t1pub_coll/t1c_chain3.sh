#!/bin/bash
# T1pub collection driver on drc GPU 4 (coordinator 12-13 10:0x; GPUs 0-3 are left to the owner's training, whose compute
# saturates them): block 1 = the first N_FIRST states of the order (the PER_PROB-8 draw), 27B units then step-4 units;
# block 2 = all states, 27B units then step-4 units (the clients skip finished units). STOP: run/STOP.
set -uo pipefail
C=/home/wxu/dopt_9b/t1pub/coll
log() { echo "=== $(date '+%F %T') [t1c chain3] $*" | tee -a $C/LOG.txt; }
n=$(wc -l < $C/states_t1pub.jsonl); N1=$(cat $C/N_FIRST)
done_n() { ls $C/run/C 2>/dev/null | grep -c "__$1_[0-9]*\.jsonl$"; }
log "start: $n states (block 1: $N1); g27 $(done_n g27)/$((2 * n)), cs3 $(done_n cs3)/$((3 * n)) done"
for X in "g27 $N1" "cs3 $N1" "g27 0" "cs3 0"; do
  set -- $X
  [ -e $C/run/STOP ] && { log "STOP"; exit 0; }
  if [ $2 -gt 0 ]; then MAXST=$2 ROLE=$1 GPUS=4 bash $C/t1c_drc.sh; else ROLE=$1 GPUS=4 bash $C/t1c_drc.sh; fi
  log "$1 run ended (states cap $2): g27 $(done_n g27)/$((2 * n)), cs3 $(done_n cs3)/$((3 * n)) done"
done
log "end"

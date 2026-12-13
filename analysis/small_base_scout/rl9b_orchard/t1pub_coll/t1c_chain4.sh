#!/bin/bash
# T1pub collection driver on drc GPU 4 after chain3 (coordinator 12-13 10:3x: "Keep drc on the list in draw order"): drc's part
# of the split list (states_drc_split.jsonl = the first K states of the draw order, t1c_split_drc.sh) in blocks of 20 states
# in order after block 1: per block the 27B units, then the step-4 units (--max-states caps the block; clients skip finished
# units). Waits for chain3 (pid $1) to end, then installs states_drc_split.jsonl as states_t1pub.jsonl (temp name + mv) and
# rewrites MD5SUMS_t1c; at each block start the list is installed again if states_drc_split.jsonl is newer (a re-split).
# GPUs 0-3 stay with the owner's training. STOP: run/STOP.
set -uo pipefail
C=/home/wxu/dopt_9b/t1pub/coll; P3=$1
log() { echo "=== $(date '+%F %T') [t1c chain4] $*" | tee -a $C/LOG.txt; }
done_n() { ls $C/run/C 2>/dev/null | grep -c "__$1_[0-9]*\.jsonl$"; }
install_list() {
  [ $C/states_drc_split.jsonl -nt $C/states_t1pub.jsonl ] || return 0
  cp $C/states_drc_split.jsonl $C/.st4.tmp && mv $C/.st4.tmp $C/states_t1pub.jsonl
  (cd $C && md5sum lab27_collect.py states_t1pub.jsonl pool/pool.jsonl t1c_drc.sh t1c_env.sh > MD5SUMS_t1c.new && mv MD5SUMS_t1c.new MD5SUMS_t1c)
  log "states_t1pub.jsonl = states_drc_split.jsonl ($(wc -l < $C/states_t1pub.jsonl) states); MD5SUMS_t1c rewritten"
}
log "waiting for chain3 (pid $P3)"
while kill -0 $P3 2>/dev/null; do sleep 60; done
[ -s $C/states_drc_split.jsonl ] || { log "ABORT: states_drc_split.jsonl missing"; exit 2; }
M=$(cat $C/N_FIRST)
while :; do
  [ -e $C/run/STOP ] && { log "STOP"; exit 0; }
  install_list
  n=$(wc -l < $C/states_t1pub.jsonl)
  [ $M -ge $n ] && break
  M=$((M + 20)); [ $M -gt $n ] && M=$n
  for R in g27 cs3; do
    [ -e $C/run/STOP ] && { log "STOP"; exit 0; }
    MAXST=$M ROLE=$R GPUS=4 bash $C/t1c_drc.sh
    log "$R run ended (states cap $M of $n): g27 $(done_n g27), step-4 $(done_n cs3) units done in run/C"
  done
done
log "end: drc list done ($n states)"

#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 T1pub collection on this chain job's 4 H100s after 83_evallab27s5_9b
# (coordinator 12-13 10:3x: "prepare the Orchard node to take the same unit list after stage 83 ends ... unit claiming shared
# or the list split so no unit is done twice"). Runs dopt_b1_9b/lab27/t1c/lab27_chain_t1c.sh (lab27_chain_r5.sh with the
# T1pub inputs): Qwen3.8-27B ("g27", 2 units per state) and the step-4 model ("cs3" role, 3 units per state, merged by
# r5/r5_merge.sh) on lab27/t1c/states_orch.jsonl, the states of the T1pub draw that drc does not take (list split: drc the
# front of the draw order, Orchard the rest from the back). Rerun while units remain and a run reduced them, as stage 81.
# Waits up to 6 h for lab27/t1c/READY (states, pool and MD5SUMS_t1c installed). Starts the Drive sync of run/C and run/done on
# this node (up/sync_orchard_t1c_node.sh; it ends with a last pass after the stage exits).
# Stop: touch lab27/t1c/run/STOP (clients stop claiming; per-decision checkpoints kept; exit 0).
# Exit codes: 0 no unit left, or STOP; 2 inputs changed / design0 check failed; 3 GPUs not free; 4 not installed in 6 h or a
# run reduced no unit; 75 chain USR1 (resumable: the rerun resumes the units from their checkpoints).
set -uo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; X=$L/t1c; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [84_lab27t1c_9b] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 84_lab27t1c_9b
[ -e $X/run/STOP ] && { log "lab27/t1c/run/STOP present: nothing to do"; exit 0; }
START=/tmp/84_lab27t1c_start_${SLURM_JOB_ID:-$$}; touch $START
# Drive sync of this site's results on this node for the stage's lifetime (coordinator 12-13 11:3x; replaces the login-node loop)
mkdir -p $X/logs
setsid bash $X/up/sync_orchard_t1c_node.sh $$ >> $X/logs/sync_node_${SLURM_JOB_ID:-$$}.log 2>&1 < /dev/null &
log "Drive sync started on $(hostname -s) (pid $!, log lab27/t1c/logs/sync_node_${SLURM_JOB_ID:-$$}.log)"
T0=$(date +%s)
until [ -e $X/READY ]; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then log "chain USR1 while waiting for READY (resumable)"; ub_fix_marker 84_lab27t1c_9b; rm -f $START; ub_fix_marker 84_lab27t1c_9b; exit 75; fi
  [ -e $X/run/STOP ] && { rm -f $START; log "run/STOP"; exit 0; }
  [ $(( $(date +%s) - T0 )) -lt 21600 ] || { rm -f $START; log "lab27/t1c/READY not written in 6 h: exit 4"; exit 4; }
  sleep 60
done
(cd $X && md5sum -c --quiet MD5SUMS_t1c) || { rm -f $START; log "ABORT: MD5SUMS_t1c check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { rm -f $START; log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
EP=""
stop_ep() { [ -n "$EP" ] && ub_stop_tree 84_lab27t1c_9b $EP; rm -f $START; }
watch_ep() {   # wait for $EP; on chain USR1 exit 75, on run/STOP exit 0; returns the work's rc in WRC
  while kill -0 $EP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1: stopping (resumable)"
      ub_fix_marker 84_lab27t1c_9b; stop_ep; ub_fix_marker 84_lab27t1c_9b; exit 75
    fi
    if [ -e $X/run/STOP ]; then log "run/STOP: stopping (checkpoints kept)"; stop_ep; exit 0; fi
    sleep 30
  done
  wait $EP; WRC=$?; EP=""
}
prev=-1; run=0
while :; do
  run=$((run + 1)); LF=/tmp/84_lab27t1c_left_${SLURM_JOB_ID:-$$}_$run; rm -f $LF
  log "run $run: lab27_chain_t1c.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?} ($(wc -l < $X/states_orch.jsonl) states)"
  R3B_LEFT_FILE=$LF setsid bash $X/lab27_chain_t1c.sh &
  EP=$!; watch_ep; rc=$WRC
  if [ $rc -ne 0 ] && [ $rc -ne 1 ]; then rm -f $START; log "run $run: lab27_chain_t1c.sh rc=$rc"; exit $rc; fi
  read LG LC CR < $LF 2>/dev/null || { rm -f $START; log "run $run: rc=$rc and no unit count written: exit 4"; exit 4; }
  n=$((LG + LC))
  log "run $run ended rc=$rc: left g27 $LG, step-4 $LC, crashed clients $CR"
  [ $n -eq 0 ] && { rm -f $START; log "no unit left: end"; exit 0; }
  if [ $prev -ge 0 ] && [ $n -ge $prev ]; then rm -f $START; log "units left ($n) and run $run reduced none: exit 4"; exit 4; fi
  prev=$n
  sleep 30
done

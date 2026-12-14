#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 T1pub extra-state collection, Orchard part (coordinator 12-14 10:0x: "Put the
# four Orchard GPUs on that same collection at once ... Split the state list with drc so no state is collected twice").
# Stage 84 (84_lab27t1c_9b.sh) with the list lab27/t1c/states_orch_x.jsonl: the 57 extra states of orders 7180-7236 (drc's
# states_drc_split.jsonl lines 263-319, md5 457dffae; drc keeps lines 1-262 = through order 7179 and ends after its block
# 7160-7179). Their step-4 units are done (Orchard run/done); their 27B units (114) run here: lab27_chain_t1cx.sh =
# lab27_chain_t1c.sh with this list, tag t1cxchain and MD5SUMS_t1cx (both slots on the 27B, TP2, 40 sessions each; 3 solve
# slots per client from the 64 CPUs = 12 T1pub calls = 48 ngspice decks at once). Same run dir lab27/t1c/run (claims, done),
# pool, client, harness and solver stack; the node Drive sync of stage 84 (up/sync_orchard_t1c_node.sh).
# Stop: touch lab27/t1c/run/STOP (clients stop claiming; per-decision checkpoints kept; exit 0).
# Exit codes: 0 no unit left, or STOP; 2 inputs changed / design0 check failed; 3 GPUs not free; 4 a run reduced no unit;
# 75 chain USR1 (resumable: the rerun resumes the units from their checkpoints).
set -uo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; X=$L/t1c; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [93_lab27t1cx_9b] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 93_lab27t1cx_9b
[ -e $X/run/STOP ] && { log "lab27/t1c/run/STOP present: nothing to do"; exit 0; }
START=/tmp/93_lab27t1cx_start_${SLURM_JOB_ID:-$$}; touch $START
# Drive sync of this site's results on this node for the stage's lifetime (coordinator 12-13 11:3x; replaces the login-node loop)
mkdir -p $X/logs
setsid bash $X/up/sync_orchard_t1c_node.sh $$ >> $X/logs/sync_node_${SLURM_JOB_ID:-$$}.log 2>&1 < /dev/null &
log "Drive sync started on $(hostname -s) (pid $!, log lab27/t1c/logs/sync_node_${SLURM_JOB_ID:-$$}.log)"
T0=$(date +%s)
until [ -e $X/READY ]; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then log "chain USR1 while waiting for READY (resumable)"; ub_fix_marker 93_lab27t1cx_9b; rm -f $START; ub_fix_marker 93_lab27t1cx_9b; exit 75; fi
  [ -e $X/run/STOP ] && { rm -f $START; log "run/STOP"; exit 0; }
  [ $(( $(date +%s) - T0 )) -lt 21600 ] || { rm -f $START; log "lab27/t1c/READY not written in 6 h: exit 4"; exit 4; }
  sleep 60
done
(cd $X && md5sum -c --quiet MD5SUMS_t1cx) || { rm -f $START; log "ABORT: MD5SUMS_t1cx check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { rm -f $START; log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
EP=""
stop_ep() { [ -n "$EP" ] && ub_stop_tree 93_lab27t1cx_9b $EP; rm -f $START; }
watch_ep() {   # wait for $EP; on chain USR1 exit 75, on run/STOP exit 0; returns the work's rc in WRC
  while kill -0 $EP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1: stopping (resumable)"
      ub_fix_marker 93_lab27t1cx_9b; stop_ep; ub_fix_marker 93_lab27t1cx_9b; exit 75
    fi
    if [ -e $X/run/STOP ]; then log "run/STOP: stopping (checkpoints kept)"; stop_ep; exit 0; fi
    sleep 30
  done
  wait $EP; WRC=$?; EP=""
}
prev=-1; run=0
while :; do
  run=$((run + 1)); LF=/tmp/93_lab27t1cx_left_${SLURM_JOB_ID:-$$}_$run; rm -f $LF
  log "run $run: lab27_chain_t1cx.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?} ($(wc -l < $X/states_orch_x.jsonl) states)"
  R3B_LEFT_FILE=$LF setsid bash $X/lab27_chain_t1cx.sh &
  EP=$!; watch_ep; rc=$WRC
  if [ $rc -ne 0 ] && [ $rc -ne 1 ]; then rm -f $START; log "run $run: lab27_chain_t1cx.sh rc=$rc"; exit $rc; fi
  read LG LC CR < $LF 2>/dev/null || { rm -f $START; log "run $run: rc=$rc and no unit count written: exit 4"; exit 4; }
  n=$((LG + LC))
  log "run $run ended rc=$rc: left g27 $LG, step-4 $LC, crashed clients $CR"
  [ $n -eq 0 ] && { rm -f $START; log "no unit left: end"; exit 0; }
  if [ $prev -ge 0 ] && [ $n -ge $prev ]; then rm -f $START; log "units left ($n) and run $run reduced none: exit 4"; exit 4; fi
  prev=$n
  sleep 30
done

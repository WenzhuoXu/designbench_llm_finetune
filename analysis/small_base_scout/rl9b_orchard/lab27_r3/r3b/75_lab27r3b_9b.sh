#!/bin/bash
# lab27 ROUND 3, remaining units (coordinator 12-12 11:37). Stage 74 ended at 11:25 with units left (g27 360, cs3 232)
# and wrote .done rc=0: its vLLM servers failed to restart on OSError [Errno 122] Disk quota exceeded.
# This stage = 74_lab27r3_9b.sh running dopt_b1_9b/lab27/lab27_chain_r3b.sh (HOME and caches under
# /project/community/wxu2/cache/home_r3b), in a loop:
#   - run the collection; when it ends, read the units still without a done marker (g27, cs3);
#   - none left: exit 0 (.done);
#   - units left and the run reduced them: run the collection again (the servers come back up);
#   - units left and the run did not reduce them (held by another live job such as drc's claims, or nothing could be
#     started): exit 4, so the chain writes .failed rc=4 and no .done.
# The same run3 dir, claims, done markers (drc's arrive there) and per-decision checkpoints as stage 74: finished units
# stay finished. Stop without loss: touch lab27/run3/STOP (exit 0). Exit codes: 0 no unit left, or run3/STOP; 2 input
# missing / md5; 3 GPUs not free after 10 min; 4 units left without progress; 75 chain USR1 (resumable); other = the
# collection's abort code (2, 3, 7).
set -uo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [75_lab27r3b_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 75_lab27r3b_9b
[ -e $L/run3/STOP ] && { log "lab27 run3/STOP present: nothing to do"; exit 0; }
[ -s $L/lab27_chain_r3b.sh ] || { log "ABORT: $L/lab27_chain_r3b.sh missing"; exit 2; }
(cd $L && md5sum -c --quiet MD5SUMS_r3b) || { log "ABORT: $L/MD5SUMS_r3b check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/75_lab27r3b_start_${SLURM_JOB_ID:-$$}; touch $START
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it, KILL leftovers; returns when none is
               # left and no process of ours holds a GPU of this job
  ub_stop_tree 75_lab27r3b_9b $EP
  rm -f $START
}
prev=-1; run=0
while :; do
  run=$((run + 1)); LF=/tmp/75_lab27r3b_left_${SLURM_JOB_ID:-$$}_$run; rm -f $LF
  log "run $run: lab27_chain_r3b.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
  R3B_LEFT_FILE=$LF setsid bash $L/lab27_chain_r3b.sh &
  EP=$!
  while kill -0 $EP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1: stopping the collection (resumable)"
      ub_fix_marker 75_lab27r3b_9b; stop_ep; ub_fix_marker 75_lab27r3b_9b; exit 75
    fi
    if [ -e $L/run3/STOP ]; then
      log "run3/STOP: stopping the collection (per-decision checkpoints kept; resumable)"
      stop_ep; exit 0
    fi
    sleep 30
  done
  wait $EP; rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 1 ]; then rm -f $START; log "run $run: lab27_chain_r3b.sh rc=$rc"; exit $rc; fi
  read LG LC CR < $LF 2>/dev/null || { rm -f $START; log "run $run: rc=$rc and no unit count written: exit 4"; exit 4; }
  n=$((LG + LC))
  log "run $run ended rc=$rc: left g27 $LG, cs3 $LC, crashed clients $CR"
  [ $n -eq 0 ] && { rm -f $START; log "no unit left: end"; exit 0; }
  if [ $prev -ge 0 ] && [ $n -ge $prev ]; then
    rm -f $START; log "units left ($n) and run $run reduced none: exit 4 (no .done)"; exit 4
  fi
  prev=$n
  sleep 30
done

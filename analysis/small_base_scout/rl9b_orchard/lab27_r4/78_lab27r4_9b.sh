#!/bin/bash
# lab27 ROUND 4 (coordinator 12-12 19:0x): round 3's collection with ONE change: the 9B that produces the states and the
# 9B's own replies is the step-3 model (lab27/step3/work/run/final, sha1 3e5fd10398f7) in place of cs3, on train-problem
# seeds no round used. Same 27B labelling units, unit format, screening and reward downstream; HOME and caches off $HOME
# (cache/home_r3b); no rc 0 with units left. Phases, each resumed from its own outputs when the stage is rerun:
#   A  lab27/r4/r4_gen.sh: merge the step-3 adapter (r4work/merged_lab27s3), its episodes on the 50 v4 T4 train
#      problems, seeds 0-2 (r4work/gen, GEN_DONE);
#   B  lab27/r4/r4_states.sh: the prefix pool of the seed-1/2 episodes (r4work/pool) and the round-4 states
#      (lab27/states_lab27_r4.jsonl, T4, round 3's draw rule and unit counts);
#   C  lab27/lab27_chain_r4.sh (lab27_chain_r3b.sh with run4, the round-4 states and pool, the 9B role served from
#      r4work/merged_lab27s3) in 75_lab27r3b_9b.sh's loop: rerun while units remain and the run reduced them.
# B and C are installed while A runs; the stage starts B only after lab27/r4/PHASES_READY exists and MD5SUMS_r4 checks
# (waits up to 6 h, then exit 4).
# Stop without loss: touch lab27/run4/STOP (exit 0). Exit codes: 0 no unit left, or run4/STOP; 2 input missing / md5;
# 3 GPUs not free after 10 min; 4 units left without progress, or B/C not installed in 6 h; 75 chain USR1 (resumable:
# the successor chain job reruns this stage); other = the phase's own abort code.
set -uo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; R4=$L/r4; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [78_lab27r4_9b] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 78_lab27r4_9b
mkdir -p $L/run4
[ -e $L/run4/STOP ] && { log "lab27 run4/STOP present: nothing to do"; exit 0; }
[ -s $R4/r4_gen.sh ] || { log "ABORT: $R4/r4_gen.sh missing"; exit 2; }
(cd $R4 && md5sum -c --quiet MD5SUMS_r4a) || { log "ABORT: $R4/MD5SUMS_r4a check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/78_lab27r4_start_${SLURM_JOB_ID:-$$}; touch $START
EP=""
stop_ep() { [ -n "$EP" ] && ub_stop_tree 78_lab27r4_9b $EP; rm -f $START; }
watch_ep() {   # wait for $EP; on chain USR1 exit 75, on run4/STOP exit 0; returns the work's rc in WRC
  while kill -0 $EP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1: stopping (resumable)"
      ub_fix_marker 78_lab27r4_9b; stop_ep; ub_fix_marker 78_lab27r4_9b; exit 75
    fi
    if [ -e $L/run4/STOP ]; then log "run4/STOP: stopping (resumable)"; stop_ep; exit 0; fi
    sleep 30
  done
  wait $EP; WRC=$?; EP=""
}
# ---- A: step-3 episodes on the T4 train problems
log "phase A: r4_gen.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $R4/r4_gen.sh &
EP=$!; watch_ep
[ $WRC -eq 0 ] || { rm -f $START; log "r4_gen.sh rc=$WRC"; exit $WRC; }
# ---- B: pool + states (installed while A ran)
T0=$(date +%s)
until [ -e $R4/PHASES_READY ]; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then log "chain USR1 while waiting for B/C (resumable)"; ub_fix_marker 78_lab27r4_9b; rm -f $START; ub_fix_marker 78_lab27r4_9b; exit 75; fi
  [ -e $L/run4/STOP ] && { rm -f $START; log "run4/STOP"; exit 0; }
  [ $(( $(date +%s) - T0 )) -lt 21600 ] || { rm -f $START; log "B/C not installed in 6 h: exit 4"; exit 4; }
  sleep 60
done
(cd $R4 && md5sum -c --quiet MD5SUMS_r4) || { rm -f $START; log "ABORT: $R4/MD5SUMS_r4 check failed"; exit 2; }
log "phase B: r4_states.sh"
setsid bash $R4/r4_states.sh &
EP=$!; watch_ep
[ $WRC -eq 0 ] || { rm -f $START; log "r4_states.sh rc=$WRC"; exit $WRC; }
# ---- C: collection, rerun while units remain and a run reduced them
prev=-1; run=0
while :; do
  run=$((run + 1)); LF=/tmp/78_lab27r4_left_${SLURM_JOB_ID:-$$}_$run; rm -f $LF
  log "phase C run $run: lab27_chain_r4.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
  R3B_LEFT_FILE=$LF setsid bash $L/lab27_chain_r4.sh &
  EP=$!; watch_ep; rc=$WRC
  if [ $rc -ne 0 ] && [ $rc -ne 1 ]; then rm -f $START; log "run $run: lab27_chain_r4.sh rc=$rc"; exit $rc; fi
  read LG LC CR < $LF 2>/dev/null || { rm -f $START; log "run $run: rc=$rc and no unit count written: exit 4"; exit 4; }
  n=$((LG + LC))
  log "run $run ended rc=$rc: left g27 $LG, 9B (lab27s3) $LC, crashed clients $CR"
  [ $n -eq 0 ] && { rm -f $START; log "no unit left: end"; exit 0; }
  if [ $prev -ge 0 ] && [ $n -ge $prev ]; then
    rm -f $START; log "units left ($n) and run $run reduced none: exit 4 (no .done)"; exit 4
  fi
  prev=$n
  sleep 30
done

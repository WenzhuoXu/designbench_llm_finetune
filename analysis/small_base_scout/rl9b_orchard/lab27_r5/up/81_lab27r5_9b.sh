#!/bin/bash
# lab27 ROUND 5 (coordinator 12-13 02:0x): round 4's stage (78_lab27r4_9b.sh) on the new family versions. The 9B that
# produces the states and the 9B's own replies is the step-4 model (lab27/step4/work/run/final, stage 79; sha1 read after
# step 4's run/DONE); the problems are the v4.2 T4 train set (stdeval train_prelim.jsonl, rev2) and the 50 T2pub train
# problems; every solve runs in the harness copy lab27/r5/harness_r5 (registry T4 -> t4_thermal_r2.ThermalEnvR2, so the
# family id stays "T4" and the T4 log-cost reward and row filter apply unchanged; T2pub registered). Same 27B labelling
# units, unit format and downstream as round 4; HOME and caches off $HOME (cache/home_r3b); no rc 0 with units left.
# Nothing is trained from round 5 here. Phases, each resumed from its own outputs when the stage is rerun:
#   A  lab27/r5/r5_gen.sh: merge the step-4 adapter (node-local /tmp/lab27r5_merged_lab27s4), its episodes on the 50 T4
#      v4.2 and 50 T2pub train problems, seeds 0-2 (r5work/gen, GEN_DONE);
#   B  lab27/r5/r5_states.sh: rev2 header check, the prefix pool of the seed-1/2 episodes (r5work/pool), and the round-5
#      states (lab27/states_lab27_r5.jsonl: round 4's draw per family, 370 T4 + 370 T2pub);
#   C  lab27/lab27_chain_r5.sh (lab27_chain_r4.sh with run5, the round-5 states and pool, harness_r5, the 9B role served
#      from the step-4 merge) in round 4's loop: rerun while units remain and the run reduced them.
# All phases are installed before the stage can start (install_r5.sh writes PHASES_READY last).
# Stop without loss: touch lab27/run5/STOP (exit 0). Exit codes: 0 no unit left, or run5/STOP; 2 input missing / md5;
# 3 GPUs not free after 10 min; 4 units left without progress; 75 chain USR1 (resumable: the successor chain job reruns
# this stage); other = the phase's own abort code.
set -uo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; R5=$L/r5; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [81_lab27r5_9b] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 81_lab27r5_9b
mkdir -p $L/run5
[ -e $L/run5/STOP ] && { log "lab27 run5/STOP present: nothing to do"; exit 0; }
[ -s $R5/r5_gen.sh ] || { log "ABORT: $R5/r5_gen.sh missing"; exit 2; }
(cd $R5 && md5sum -c --quiet MD5SUMS_r5a) || { log "ABORT: $R5/MD5SUMS_r5a check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/81_lab27r5_start_${SLURM_JOB_ID:-$$}; touch $START
EP=""
stop_ep() { [ -n "$EP" ] && ub_stop_tree 81_lab27r5_9b $EP; rm -f $START; }
watch_ep() {   # wait for $EP; on chain USR1 exit 75, on run5/STOP exit 0; returns the work's rc in WRC
  while kill -0 $EP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1: stopping (resumable)"
      ub_fix_marker 81_lab27r5_9b; stop_ep; ub_fix_marker 81_lab27r5_9b; exit 75
    fi
    if [ -e $L/run5/STOP ]; then log "run5/STOP: stopping (resumable)"; stop_ep; exit 0; fi
    sleep 30
  done
  wait $EP; WRC=$?; EP=""
}
# ---- A: step-4 episodes on the v4.2 T4 and T2pub train problems
log "phase A: r5_gen.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $R5/r5_gen.sh &
EP=$!; watch_ep
[ $WRC -eq 0 ] || { rm -f $START; log "r5_gen.sh rc=$WRC"; exit $WRC; }
# ---- B: pool + states (installed with the stage)
T0=$(date +%s)
until [ -e $R5/PHASES_READY ]; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then log "chain USR1 while waiting for B/C (resumable)"; ub_fix_marker 81_lab27r5_9b; rm -f $START; ub_fix_marker 81_lab27r5_9b; exit 75; fi
  [ -e $L/run5/STOP ] && { rm -f $START; log "run5/STOP"; exit 0; }
  [ $(( $(date +%s) - T0 )) -lt 21600 ] || { rm -f $START; log "B/C not installed in 6 h: exit 4"; exit 4; }
  sleep 60
done
(cd $R5 && md5sum -c --quiet MD5SUMS_r5) || { rm -f $START; log "ABORT: $R5/MD5SUMS_r5 check failed"; exit 2; }
log "phase B: r5_states.sh"
setsid bash $R5/r5_states.sh &
EP=$!; watch_ep
[ $WRC -eq 0 ] || { rm -f $START; log "r5_states.sh rc=$WRC"; exit $WRC; }
# ---- C: collection, rerun while units remain and a run reduced them
prev=-1; run=0
while :; do
  run=$((run + 1)); LF=/tmp/81_lab27r5_left_${SLURM_JOB_ID:-$$}_$run; rm -f $LF
  log "phase C run $run: lab27_chain_r5.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
  R3B_LEFT_FILE=$LF setsid bash $L/lab27_chain_r5.sh &
  EP=$!; watch_ep; rc=$WRC
  if [ $rc -ne 0 ] && [ $rc -ne 1 ]; then rm -f $START; log "run $run: lab27_chain_r5.sh rc=$rc"; exit $rc; fi
  read LG LC CR < $LF 2>/dev/null || { rm -f $START; log "run $run: rc=$rc and no unit count written: exit 4"; exit 4; }
  n=$((LG + LC))
  log "run $run ended rc=$rc: left g27 $LG, 9B (lab27s4) $LC, crashed clients $CR"
  [ $n -eq 0 ] && { rm -f $START; log "no unit left: end"; exit 0; }
  if [ $prev -ge 0 ] && [ $n -ge $prev ]; then
    rm -f $START; log "units left ($n) and run $run reduced none: exit 4 (no .done)"; exit 4
  fi
  prev=$n
  sleep 30
done

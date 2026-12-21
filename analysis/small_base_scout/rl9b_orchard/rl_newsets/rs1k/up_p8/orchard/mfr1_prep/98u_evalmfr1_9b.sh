#!/bin/bash
# 98u_evalmfr1_9b: held-out measurement of path stage 11 (mfr1; coordinator 12-21, STAGE11_GEMINI.md section 3.6),
# built from 98s_evalcbr1_9b by mfr1_prep/make_eval_mfr1.py (names cbr1 -> mfr1, 98s -> 98u, 98r -> 98t); own target
# T3 (b) raw S_40 against fcr1g17 (the run's start), every family beside it against fcr1g17, cbr1g7, pkb1g18 and cs3,
# held-out think-budget rate per family. (98s's:)
# 98s_evalcbr1_9b: held-out measurement of path stage 10 (cbr1; coordinator 12-21, STAGE10_GEMINI.md section 3.6),
# built from 98q_evalfcr1_9b by mfr1_prep/make_eval_mfr1.py (names fcr1 -> mfr1, 98q -> 98u, 98p -> 98t); own target
# T3 (b) raw S_40 against fcr1g17 (the run's start), every family beside it against fcr1g17, pkb1g18 and cs3. (98q's:)
# 98q_evalfcr1_9b: held-out measurement of path stage 9 (fcr1; coordinator 12-20 09:20, STAGE9_GEMINI.md section 5),
# built from 98o_evalexr1_9b by mfr1_prep/make_eval_mfr1.py (names exr1 -> mfr1, 98o -> 98u, 98n -> 98t); own target
# T3 (b) raw S_40 against pkb1g18 (the run's start), every other family beside it against pkb1g18 and cs3. (98o's header:)
# 98o_evalexr1_9b: held-out measurement of path stage 8 (exr1; coordinator 12-19 05:45, STAGE8_GEMINI.md section 2.6),
# built from 98m_evaltxr1_9b by mfr1_prep/make_eval_mfr1.py (names txr1 -> mfr1, imp1g17 -> pkb1g18). (98m's header:)
# built from 98k_evalpkb1_9b by mfr1_prep/make_eval_mfr1.py. References pkb1g18 (primary: T1pub raw (b)), pkb1g18, cs3.
# (98k's header, names written mfr1:)
# = stage 98i_evalimp1_9b with every imp1 name written mfr1: mfr1's stop checkpoint merged on its start, T4 (10 x 3), T1pub
# (4 x 3), T3 (10 x 3), T2pub (10 x 3), seeds 0-2, B 40, by dopt_b1_9b/mfr1_prep/eval_mfr1.sh, output dopt_b1_9b/mfr1_eval,
# every family with harness_rs1; raw tables against the run's actual start and cs3 (mfr1_prep/readouts_mfr1.sh); T4 also
# by the v4.2 finished scorer. Reading: variant A = T4 (b) best-class finished S_40, variant B = T1pub raw (b).
# Stop: touch dopt_b1_9b/mfr1_eval/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_evalmfr1) / usr1_boundary.sh missing; 3 mfr1
# not stopped (mfr1/DONE missing) / GPUs not free; 75 chain USR1 (resumable); other = eval_mfr1.sh's rc.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; EVD=$R9/mfr1_eval; I5=$R9/mfr1_prep; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=98u_evalmfr1_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -e $EVD/STOP ] && { log "mfr1_eval/STOP present: nothing to do"; exit 0; }
(cd $I5 && md5sum -c --quiet MD5SUMS_evalmfr1) || { log "ABORT: MD5SUMS_evalmfr1 check failed"; exit 2; }
[ -e $R9/mfr1/DONE ] || { log "ABORT: $R9/mfr1/DONE missing; stage 98t has not stopped"; exit 3; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $EVD
log "start: eval_mfr1.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $I5/eval_mfr1.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $EVD/STOP ]; then
    log "mfr1_eval/STOP: stopping the measurement (checkpoints kept)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_mfr1.sh rc=$rc"
exit $rc

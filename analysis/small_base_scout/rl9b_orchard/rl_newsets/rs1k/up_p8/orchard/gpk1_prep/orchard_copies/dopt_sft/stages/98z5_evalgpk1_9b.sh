#!/bin/bash
# 98z5_evalgpk1_9b (rerun of 98z2_evalgpk1_9b, which aborted only because gpk1 had not run) (gpk1, 12-23; path stage 14, STAGE14_GEMINI.md: flat j = 0 Pass@K RL with fcr1g17-native bridges from merged_fcr1g17, run dir dopt_b1_9b/gpk1, output gpk1_eval; stage 98y3_evalsgo1L_9b renamed): held-out measurement in the 98q form; own target T4 finished S_40 paired against fcr1g17 (stored), T1pub second. (98y3 header, names written gpk1:)
# 98we_evalcbd1_9b with every cbd1 name written gpk1: gpk1's last checkpoint before its stop (amendment 9) merged on its start
# merged_fcr1g17; own target (amendment 10) T4 paired finished S_40 total against M_RL = fcr1g17 with (b) beside it; every
# family's raw tables beside it against fcr1g17, cbr1g7, pkb1g18 and cs3, held-out think-budget rate per family.
# No .failed marker: every stop that is not a measurement writes gpk1_eval/ABORTED, a line in the chain LOG.txt, and exits 0.
# (98we's header:)
# 98w_evalcbd1_9b (cbd1, 12-22): stage 98u_evalmfr1_9b with every mfr1 name written cbd1; target T4 paired finished S_40
# total against M_RL (fcr1g17) with (b) beside it (amendment 5). No .failed marker: every stop that is not a
# measurement writes cbd1_eval/ABORTED and exits 0.
# 98w_evalcbd1_9b: held-out measurement of path stage 11 (cbd1; coordinator 12-21, STAGE11_GEMINI.md section 3.6),
# built from 98s_evalcbr1_9b by cbd1_s5/make_eval_cbd1.py (names cbr1 -> cbd1, 98s -> 98u, 98r -> 98t); own target
# T3 (b) raw S_40 against fcr1g17 (the run's start), every family beside it against fcr1g17, cbr1g7, pkb1g18 and cs3,
# held-out think-budget rate per family. (98s's:)
# 98s_evalcbr1_9b: held-out measurement of path stage 10 (cbr1; coordinator 12-21, STAGE10_GEMINI.md section 3.6),
# built from 98q_evalfcr1_9b by cbd1_s5/make_eval_cbd1.py (names fcr1 -> cbd1, 98q -> 98u, 98p -> 98t); own target
# T3 (b) raw S_40 against fcr1g17 (the run's start), every family beside it against fcr1g17, pkb1g18 and cs3. (98q's:)
# 98q_evalfcr1_9b: held-out measurement of path stage 9 (fcr1; coordinator 12-20 09:20, STAGE9_GEMINI.md section 5),
# built from 98o_evalexr1_9b by cbd1_s5/make_eval_cbd1.py (names exr1 -> cbd1, 98o -> 98u, 98n -> 98t); own target
# T3 (b) raw S_40 against pkb1g18 (the run's start), every other family beside it against pkb1g18 and cs3. (98o's header:)
# 98o_evalexr1_9b: held-out measurement of path stage 8 (exr1; coordinator 12-19 05:45, STAGE8_GEMINI.md section 2.6),
# built from 98m_evaltxr1_9b by cbd1_s5/make_eval_cbd1.py (names txr1 -> cbd1, imp1g17 -> pkb1g18). (98m's header:)
# built from 98k_evalpkb1_9b by cbd1_s5/make_eval_cbd1.py. References pkb1g18 (primary: T1pub raw (b)), pkb1g18, cs3.
# (98k's header, names written cbd1:)
# = stage 98i_evalimp1_9b with every imp1 name written cbd1: cbd1's stop checkpoint merged on its start, T4 (10 x 3), T1pub
# (4 x 3), T3 (10 x 3), T2pub (10 x 3), seeds 0-2, B 40, by dopt_b1_9b/cbd1_s5/eval_gpk1.sh, output dopt_b1_9b/cbd1_eval,
# every family with harness_rs1; raw tables against the run's actual start and cs3 (cbd1_s5/readouts_cbd1.sh); T4 also
# by the v4.2 finished scorer. Reading: variant A = T4 (b) best-class finished S_40, variant B = T1pub raw (b).
# Stop: touch dopt_b1_9b/gpk1_eval/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_evalgpk1) / usr1_boundary.sh missing; 3 cbd1
# not stopped (cbd1/DONE missing) / GPUs not free; 75 chain USR1 (resumable); other = eval_gpk1.sh's rc.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; EVD=$R9/gpk1_eval; I5=$R9/gpk1_s; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=98z5_evalgpk1_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; mkdir -p $EVD; date > $EVD/ABORTED; echo "$(date '+%F %T') stage $ME ABORT (exit 0; gpk1_eval/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $EVD/STOP ] && { log "gpk1_eval/STOP present: nothing to do"; exit 0; }
(cd $I5 && md5sum -c --quiet MD5SUMS_evalgpk1) || { log "ABORT: MD5SUMS_evalgpk1 check failed"; mkdir -p $EVD; date > $EVD/ABORTED; echo "$(date '+%F %T') stage $ME ABORT (exit 0; gpk1_eval/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
[ -e $R9/gpk1/DONE ] || { log "ABORT: $R9/gpk1/DONE missing; stage 98z4_gpk1_9b has not finished (gpk1/ABORTED or HOLD)"; mkdir -p $EVD; date > $EVD/ABORTED; echo "$(date '+%F %T') stage $ME ABORT (exit 0; gpk1_eval/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; mkdir -p $EVD; date > $EVD/ABORTED; echo "$(date '+%F %T') stage $ME ABORT (exit 0; gpk1_eval/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $EVD
log "start: eval_gpk1.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $I5/eval_gpk1.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $EVD/STOP ]; then
    log "gpk1_eval/STOP: stopping the measurement (checkpoints kept)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_gpk1.sh rc=$rc"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || { echo "$(date '+%F %T') eval_gpk1.sh rc=$rc" > $EVD/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: eval_gpk1.sh rc=$rc ($(tail -2 $EVD/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-300)) (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
exit $rc

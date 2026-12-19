#!/bin/bash
# 98n_exr1_9b: path stage 8 = exr1 (coordinator 12-19 05:45; analysis/training_path_20261215/STAGE8_GEMINI.md sections 2,
# 3, 5 with the coordinator's amendments 1-6). This file is the gate only: it holds the chain's place while the build and
# the variant confirmation are completed, then runs the stage body.
#   - waits (30 s polls, at most 22 h) for $R9/exr1_prep/GO, written once the impl (impl_exr1, its MD5SUMS), the pool, the
#     start weights and the coordinator's confirmed variant line ($R9/exr1/VARIANT.yaml) are all in place;
#   - then runs $R9/exr1_prep/run_98n_exr1.sh (installed before GO, never edited after) and exits with its rc.
# A chain USR1 while waiting: exit 75 (resumable; the next chain job reruns this gate). No GPU work happens here.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/exr1_prep
ME=98n_exr1_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
START=/tmp/${ME}_gate_${SLURM_JOB_ID:-$$}; touch $START
if [ ! -e $X/GO ]; then
  log "waiting for $X/GO (impl_exr1 build and the confirmed variant line)"
  for i in $(seq 1 2640); do
    [ -e $X/GO ] && break
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1 while waiting for GO: stopped (resumable)"; ub_fix_marker $ME; rm -f $START; ub_fix_marker $ME; exit 75
    fi
    sleep 30
  done
  [ -e $X/GO ] || { log "no GO after 22 h: stopped (resumable)"; rm -f $START; exit 75; }
fi
rm -f $START
B=$X/run_98n_exr1.sh
[ -s $B ] || { log "ABORT: GO present but $B missing"; exit 3; }
log "GO present ($(head -c 300 $X/GO | tr '\n' ' ')): running $B"
exec bash $B

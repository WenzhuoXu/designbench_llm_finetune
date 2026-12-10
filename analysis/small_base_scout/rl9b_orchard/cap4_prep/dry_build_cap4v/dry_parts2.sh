#!/bin/bash
# cap4v dry build, credit part again after the prover claim change (claim only when a process is free; heartbeat takeover).
# Run as overlapping steps inside two of my running prover jobs (preempt queue saturated):
#   dry_parts2.sh C   credit over cap2 update 44 into credit2 (trainer-node servers, 8 + 8 processes)
#   dry_parts2.sh D   one companion server (--companion credit2/prover, 16 processes) on another node; ends on credit2/DONE
# Timing is from the first credit run (job 184509, own node); this run checks the multi-server path.
set -u
PART=$1
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/cap4_prep; IMPL=$P/impl_cap4v; D=$P/dry_build_cap4v
VPY=$W/envs/verl/bin/python
source $W/dopt/solvers/env.sh
export DOPT_B1_9B_IMPL=$IMPL PYTHONNOUSERSITE=1
export DOPT_B1_PYTHONPATH=$R9/harness:$IMPL
export DOPT_B1_RUN=$D/credit2 DOPT_B1_ROLLOUT_DIR=$R9/cap2/rollouts_gpg
export DOPT_B1_VF_MODELS=$R9/vm_data/V_F_v4 DOPT_B1_VF_ARCHIVE=$R9/vm_data/ext_v4 DOPT_B1_VF_REPLAY=$R9/vm_data/ext_v4
export DOPT_B1_PROVER_REPORT=$R9/vm_data/prover/prover_report_partial_1932.json DOPT_B1_PROVER_COMPANION=
echo "[dry2 $PART] $(date +%FT%T) $(hostname) job ${SLURM_JOB_ID:-?}"
cd $IMPL
if [ "$PART" = C ]; then
  t0=$(date +%s)
  rm -rf $D/credit2; mkdir -p $D/credit2
  PYTHONPATH=$R9/harness:$IMPL $VPY scripts/dry_build_cap4v.py credit --config configs/b1_9b_cap4v.yaml \
    --run $R9/cap2 --step 44 --gen-s 60 --out $D/credit2 > $D/credit2.log 2>&1; echo "[dry2 C] credit rc=$? $(( $(date +%s) - t0 )) s"
  touch $D/credit2/DONE
else
  for i in $(seq 60); do [ -d $D/credit2/prover ] && break; sleep 5; done
  PYTHONPATH=$R9/harness:$IMPL OMP_NUM_THREADS=1 "$DOPT_PYTHON" -m dopt_vm.prover --companion $D/credit2/prover --workers 16 \
    > $D/credit2_companion.log 2>&1; echo "[dry2 D] companion rc=$?"
fi
echo "[dry2 $PART] $(date +%FT%T) end"

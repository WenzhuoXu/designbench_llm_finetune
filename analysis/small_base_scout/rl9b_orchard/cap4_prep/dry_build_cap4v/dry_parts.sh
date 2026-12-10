#!/bin/bash
# cap4v dry build, run as an overlapping step inside one of my running prover jobs (the preempt queue is saturated: job 184509
# pending on priority). Same commands as run_dry.sbatch, split in two parts that run side by side:
#   dry_parts.sh A   draw + seed (build_cap4v_seed.sh from cap2 step 44, no Drive copy) + SEED.md5 check
#   dry_parts.sh B   credit (archive = ext_v4's, which the cap2-step-44 seed copies unchanged)
# Timings are taken on a node shared with the prover workers of that job.
set -u
PART=$1
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/cap4_prep; IMPL=$P/impl_cap4v; D=$P/dry_build_cap4v
VPY=$W/envs/verl/bin/python
source $W/dopt/solvers/env.sh
export DOPT_B1_9B_IMPL=$IMPL PYTHONNOUSERSITE=1
export DOPT_B1_PYTHONPATH=$R9/harness:$IMPL
export DOPT_B1_RUN=$D/credit DOPT_B1_ROLLOUT_DIR=$R9/cap2/rollouts_gpg
export DOPT_B1_VF_MODELS=$R9/vm_data/V_F_v4 DOPT_B1_VF_ARCHIVE=$R9/vm_data/ext_v4 DOPT_B1_VF_REPLAY=$R9/vm_data/ext_v4
export DOPT_B1_PROVER_REPORT=$R9/vm_data/prover/prover_report_partial_1932.json DOPT_B1_PROVER_COMPANION=
echo "[dry $PART] $(date +%FT%T) $(hostname) job ${SLURM_JOB_ID:-?} nproc $(nproc)"
cd $IMPL
if [ "$PART" = A ]; then
  t0=$(date +%s)
  PYTHONPATH=$IMPL $VPY scripts/dry_build_cap4v.py draw --config configs/b1_9b_cap4v.yaml \
    --state $R9/cap2/ckpt_gpg/global_step_44/data.pt --out $D > $D/draw.log 2>&1; echo "[dry A] draw rc=$? $(( $(date +%s) - t0 )) s"
  t0=$(date +%s)
  rm -rf $D/run_seed
  SRC_RUN=$R9/cap2 SRC_STEP=44 RUN=$D/run_seed START_SHA1=dry SEED_NO_DRIVE=1 VF_EXT=$R9/vm_data/ext_v4 \
    bash $IMPL/scripts/build_cap4v_seed.sh > $D/seed.log 2>&1; rc=$?
  (cd $D/run_seed && md5sum -c --quiet SEED.md5) > $D/seed_check.log 2>&1; echo "[dry A] seed rc=$rc check rc=$? $(( $(date +%s) - t0 )) s"
  rm -rf $D/run_seed/ckpt_gpg/global_step_44
else
  t0=$(date +%s)
  rm -rf $D/credit; mkdir -p $D/credit
  PYTHONPATH=$R9/harness:$IMPL $VPY scripts/dry_build_cap4v.py credit --config configs/b1_9b_cap4v.yaml \
    --run $R9/cap2 --step 44 --out $D/credit > $D/credit.log 2>&1; echo "[dry B] credit rc=$? $(( $(date +%s) - t0 )) s"
fi
echo "[dry $PART] $(date +%FT%T) end"

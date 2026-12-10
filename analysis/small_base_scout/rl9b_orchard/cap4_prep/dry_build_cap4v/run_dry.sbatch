#!/bin/bash
#SBATCH -p preempt
#SBATCH -c 32
#SBATCH --mem=150G
#SBATCH -t 02:00:00
#SBATCH -J cap4v_dry
#SBATCH -o /project/community/wxu2/dopt_b1_9b/cap4_prep/dry_build_cap4v/dry_%j.out
# cap4v dry build (stage 64; coordinator 12-09 build order: against cap2's step-44 checkpoint). CPU only; cap2 only read.
#   1 draw    one update's 64 starts from cap2 global_step_44's sampler state with b1_9b_cap4v.yaml
#   2 seed    build_cap4v_seed.sh from cap2 step 44 into $D/run_seed (no Drive copy), then its SEED.md5 check
#   3 credit  cap2's stored update 44 through the trainer's cap4v code: prover hook (this node only, no companions), extractor
#             against run_seed's archive, V_F v4 scores, estimator g (self-seeded), background refresh; times
set -u
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/cap4_prep; IMPL=$P/impl_cap4v; D=$P/dry_build_cap4v
VPY=$W/envs/verl/bin/python
source $W/dopt/solvers/env.sh
export DOPT_B1_9B_IMPL=$IMPL PYTHONNOUSERSITE=1
export DOPT_B1_PYTHONPATH=$R9/harness:$IMPL
export DOPT_B1_RUN=$D/credit DOPT_B1_ROLLOUT_DIR=$R9/cap2/rollouts_gpg
export DOPT_B1_VF_MODELS=$R9/vm_data/V_F_v4 DOPT_B1_VF_ARCHIVE=$D/run_seed/vf/archive0 DOPT_B1_VF_REPLAY=$R9/vm_data/ext_v4
export DOPT_B1_PROVER_REPORT=$R9/vm_data/prover/prover_report_partial_1932.json DOPT_B1_PROVER_COMPANION=
echo "[dry] $(date +%FT%T) $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?}"
cd $IMPL
t0=$(date +%s)
PYTHONPATH=$IMPL $VPY scripts/dry_build_cap4v.py draw --config configs/b1_9b_cap4v.yaml \
  --state $R9/cap2/ckpt_gpg/global_step_44/data.pt --out $D > $D/draw.log 2>&1; echo "[dry] draw rc=$? $(( $(date +%s) - t0 )) s"
t0=$(date +%s)
rm -rf $D/run_seed
SRC_RUN=$R9/cap2 SRC_STEP=44 RUN=$D/run_seed START_SHA1=dry SEED_NO_DRIVE=1 VF_EXT=$R9/vm_data/ext_v4 \
  bash $IMPL/scripts/build_cap4v_seed.sh > $D/seed.log 2>&1; rc=$?
(cd $D/run_seed && md5sum -c --quiet SEED.md5) > $D/seed_check.log 2>&1; echo "[dry] seed rc=$rc check rc=$? $(( $(date +%s) - t0 )) s"
t0=$(date +%s)
rm -rf $D/credit; mkdir -p $D/credit
PYTHONPATH=$R9/harness:$IMPL $VPY scripts/dry_build_cap4v.py credit --config configs/b1_9b_cap4v.yaml \
  --run $R9/cap2 --step 44 --out $D/credit > $D/credit.log 2>&1; echo "[dry] credit rc=$? $(( $(date +%s) - t0 )) s"
rm -rf $D/run_seed/ckpt_gpg/global_step_44          # 2 GB copy of cap2's checkpoint: md5 checked above, not kept
echo "[dry] $(date +%FT%T) end"

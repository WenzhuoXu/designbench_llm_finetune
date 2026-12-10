#!/bin/bash
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=150G
#SBATCH -t 01:30:00
#SBATCH -J cap4v_dry3
#SBATCH -o /project/community/wxu2/dopt_b1_9b/cap4_prep/dry_build_cap4v/dry3_%j.out
# cap4v 6-call amendment dry build (coordinator 12-10 build order; AMEND_cap4v_6call_20261210.md): run_dry.sbatch's three parts
# with the amended tree $R9/cap4_prep/impl_cap4v (k_calls 6, n 4, gae_lambda 1.0, ppo_mini_batch_size 448, learner-end at
# B - calls >= 2, zero-alpha_F lone siblings, prover cells with alpha_mu > 0). CPU only; cap2 only read.
#   1 draw    one update's 64 starts from cap2 global_step_44's sampler state
#   2 seed    build_cap4v_seed.sh from cap2 step 44 into $D/run_seed3 (no Drive copy), then its SEED.md5 check
#   3 credit  cap2's stored update 44 through the trainer's cap4v code (credit3): prover hook with the 22:23 partial prover
#             report (alpha_mu > 0 in T1|improve and T4|improve only), trainer-node servers only; the stored logs predate the
#             phase0 header, so the generation-phase server defers them until expected.jsonl; extractor, V_F v4, estimator g
#             (lambda 1, self-seeded), background refresh; times
set -u
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/cap4_prep; IMPL=$P/impl_cap4v; D=$P/dry_build_cap4v
VPY=$W/envs/verl/bin/python
source $W/dopt/solvers/env.sh
export DOPT_B1_9B_IMPL=$IMPL PYTHONNOUSERSITE=1
export DOPT_B1_PYTHONPATH=$R9/harness:$IMPL
export DOPT_B1_RUN=$D/credit3 DOPT_B1_ROLLOUT_DIR=$R9/cap2/rollouts_gpg
export DOPT_B1_VF_MODELS=$R9/vm_data/V_F_v4 DOPT_B1_VF_ARCHIVE=$R9/vm_data/ext_v4 DOPT_B1_VF_REPLAY=$R9/vm_data/ext_v4
export DOPT_B1_PROVER_REPORT=$R9/vm_data/prover/prover_report_partial_2223.json DOPT_B1_PROVER_COMPANION=
echo "[dry3] $(date +%FT%T) $(hostname) job ${SLURM_JOB_ID:-?} cpus ${SLURM_CPUS_PER_TASK:-?}"
(cd $IMPL && md5sum -c --quiet MD5SUMS) && echo "[dry3] impl MD5SUMS ok" || echo "[dry3] impl MD5SUMS FAIL"
cd $IMPL
t0=$(date +%s)
PYTHONPATH=$IMPL $VPY scripts/dry_build_cap4v.py draw --config configs/b1_9b_cap4v.yaml \
  --state $R9/cap2/ckpt_gpg/global_step_44/data.pt --out $D/draw3 > $D/draw3.log 2>&1; echo "[dry3] draw rc=$? $(( $(date +%s) - t0 )) s"
t0=$(date +%s)
rm -rf $D/credit3; mkdir -p $D/credit3
PYTHONPATH=$R9/harness:$IMPL $VPY scripts/dry_build_cap4v.py credit --config configs/b1_9b_cap4v.yaml \
  --run $R9/cap2 --step 44 --gen-s 30 --out $D/credit3 > $D/credit3.log 2>&1; echo "[dry3] credit rc=$? $(( $(date +%s) - t0 )) s"
t0=$(date +%s)
rm -rf $D/run_seed3
SRC_RUN=$R9/cap2 SRC_STEP=44 RUN=$D/run_seed3 START_SHA1=dry SEED_NO_DRIVE=1 VF_EXT=$R9/vm_data/ext_v4 \
  bash $IMPL/scripts/build_cap4v_seed.sh > $D/seed3.log 2>&1; rc=$?
(cd $D/run_seed3 && md5sum -c --quiet SEED.md5) > $D/seed3_check.log 2>&1; echo "[dry3] seed rc=$rc check rc=$? $(( $(date +%s) - t0 )) s"
rm -rf $D/run_seed3/ckpt_gpg/global_step_44          # 2 GB copy of cap2's checkpoint: md5 checked above, not kept
find $IMPL -name __pycache__ -type d -prune -exec rm -rf {} +
echo "[dry3] $(date +%FT%T) end"

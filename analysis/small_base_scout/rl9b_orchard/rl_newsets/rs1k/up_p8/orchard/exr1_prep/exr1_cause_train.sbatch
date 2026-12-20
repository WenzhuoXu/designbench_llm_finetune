#!/bin/bash
#SBATCH --job-name=exr1_cause
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/project/community/wxu2/dopt_b1_9b/exr1_prep/logs/exr1_cause_tr_%j.out
# coordinator 12-20 08:35: exr1 cause readout (CPU, reads only; finish caches read only)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/exr1_prep; IMPL=$R9/impl_exr1b; H=$R9/harness_rs1; B=$W/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export DOPT_T2CD_CACHE=$R9/exr1/t2cd_cache_b DOPT_T2CD_BOUND=700 DOPT_PKB1_T3_FIN_CACHE=$R9/exr1/fin_cache_t3
export DOPT_T1P_CACHE=$R9/exr1/op1p_cache DOPT_T1P_QTABLE=$IMPL/configs/q_table_exr1.json
export DOPT_EXR1_STABLE=$IMPL/configs/s_table_exr1.json DOPT_LS_STABLE=$IMPL/configs/s_table_imp1.json
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/wxu2_agf_cause_$SLURM_JOB_ID
PY=${DOPT_PYTHON:-$DOPT_PY}
$PY $X/exr1_cause_readout.py train $X/exr1_cause_train_b.json $(date -d '2026-12-19 08:30:23' +%s) $(seq 2 19)
echo "=== $(date '+%F %T') train rc=$?"

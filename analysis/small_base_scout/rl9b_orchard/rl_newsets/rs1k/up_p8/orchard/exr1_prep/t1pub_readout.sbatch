#!/bin/bash
#SBATCH --job-name=t1pub_readout
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/project/community/wxu2/dopt_b1_9b/exr1_prep/logs/t1pub_readout_%j.out
# coordinator 12-19 11:30: T1pub readout from stored files (CPU only, reads; writes exr1_prep/t1pub_readout.json)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/exr1_prep; IMPL=$R9/impl_txr1e; H=$R9/harness_rs1; B=$W/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export DOPT_T1P_CACHE=$R9/txr1/op1p_cache DOPT_T1P_QTABLE=$IMPL/configs/q_table_txr1.json DOPT_LS_STABLE=$IMPL/configs/s_table_imp1.json
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/wxu2_agf_ro_$SLURM_JOB_ID   # T1pub env import only (logged results, no solve)
echo "=== $(date '+%F %T') on $(hostname -s) job $SLURM_JOB_ID"
${DOPT_PYTHON:-$DOPT_PY} $X/t1pub_readout.py $X/t1pub_readout.json
echo "=== $(date '+%F %T') rc=$?"

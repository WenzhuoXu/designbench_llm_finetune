#!/bin/bash
#SBATCH --job-name=exr1_tree_ro
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/project/community/wxu2/dopt_b1_9b/exr1_prep/logs/exr1_tree_ro_%j.out
# coordinator 12-19 11:45 part C: exr1 T3 / T2pub trees from stored files (CPU, reads)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/exr1_prep; IMPL=$R9/impl_exr1b; H=$R9/harness_rs1; B=$W/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export DOPT_T2CD_CACHE=$R9/exr1/t2cd_cache_b DOPT_T2CD_BOUND=700 DOPT_PKB1_T3_FIN_CACHE=$R9/exr1/fin_cache_t3
export DOPT_T1P_CACHE=$R9/exr1/op1p_cache DOPT_T1P_QTABLE=$IMPL/configs/q_table_exr1.json
export DOPT_EXR1_STABLE=$IMPL/configs/s_table_exr1.json DOPT_LS_STABLE=$IMPL/configs/s_table_imp1.json
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/wxu2_agf_ro_$SLURM_JOB_ID
echo "=== $(date '+%F %T') on $(hostname -s) job $SLURM_JOB_ID"
MODE=${1:-trees}
if [ "$MODE" = probe ]; then /project/community/wxu2/envs/verl/bin/python $X/pt_probe.py $2; else
${DOPT_PYTHON:-$DOPT_PY} $X/exr1_tree_readout.py $X/exr1_tree_readout_${2:-23}.json $(date -d '2026-12-19 08:30:23' +%s) ${@:3}; fi
echo "=== $(date '+%F %T') rc=$?"

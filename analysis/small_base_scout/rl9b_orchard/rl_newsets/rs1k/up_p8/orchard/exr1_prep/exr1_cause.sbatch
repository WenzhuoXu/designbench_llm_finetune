#!/bin/bash
#SBATCH --job-name=exr1_cause
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/project/community/wxu2/dopt_b1_9b/exr1_prep/logs/exr1_cause_%j.out
# coordinator 12-20 08:35: exr1 cause readout (CPU, reads only; finish caches read only)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/exr1_prep; IMPL=$R9/impl_exr1b; H=$R9/harness_rs1; B=$W/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export DOPT_T2CD_CACHE=$R9/exr1/t2cd_cache_b DOPT_T2CD_BOUND=700 DOPT_PKB1_T3_FIN_CACHE=$R9/exr1/fin_cache_t3
export DOPT_T1P_CACHE=$R9/exr1/op1p_cache DOPT_T1P_QTABLE=$IMPL/configs/q_table_exr1.json
export DOPT_EXR1_STABLE=$IMPL/configs/s_table_exr1.json DOPT_LS_STABLE=$IMPL/configs/s_table_imp1.json
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/wxu2_agf_cause_$SLURM_JOB_ID
PY=${DOPT_PYTHON:-$DOPT_PY}
echo "=== $(date '+%F %T') on $(hostname -s) job $SLURM_JOB_ID"
E=$R9/exr1_eval/meas/runs/sft/episodes_T3/exr1_qwen35_9b_g18; P=$R9/pkb1_eval/meas/runs/sft/episodes_T3/pkb1_qwen35_9b_g18
$PY $X/exr1_cause_readout.py eval $X/exr1_cause_eval.json $R9/rs1_prep/heldout/T3.jsonl \
  "exr1g18=$E/*__s{k}.jsonl" "pkb1g18=$P/*__s{k}.jsonl"
echo "=== eval rc=$?"
python3 $X/turn_adv_inputs.py $IMPL/configs/b1_9b_exr1b.yaml $R9/exr1 19 $X/turn_adv_cause_s19 $R9/exr1/k_table_exr1.json $R9/exr1/k_table_exr1b.json \
 && /project/community/wxu2/envs/verl/bin/python $X/turn_adv_tok.py $IMPL $R9/exr1 19 $X/turn_adv_tok_s19.json $X/turn_adv_cause_s19_K.json $X/turn_adv_cause_s19_S.json
echo "=== tok rc=$?"
$PY $X/exr1_cause_readout.py train $X/exr1_cause_train.json $(date -d '2026-12-19 08:30:23' +%s) $(seq 2 19)
echo "=== $(date '+%F %T') train rc=$?"

#!/bin/bash
#SBATCH --job-name=t1p_rep_cause
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/project/community/wxu2/dopt_b1_9b/exr1_prep/logs/t1p_rep_cause_%j.out
# coordinator 12-20 08:55: txr1 T1pub|repair cause readout (CPU, reads only; op1p_cache read only)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/exr1_prep; IMPL=$R9/impl_txr1e; H=$R9/harness_rs1; B=$W/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export DOPT_T1P_CACHE=$R9/txr1/op1p_cache DOPT_T1P_QTABLE=$IMPL/configs/q_table_txr1.json DOPT_LS_STABLE=$IMPL/configs/s_table_imp1.json
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/wxu2_agf_rc_$SLURM_JOB_ID
PY=${DOPT_PYTHON:-$DOPT_PY}
echo "=== $(date '+%F %T') on $(hostname -s) job $SLURM_JOB_ID"
$PY $X/t1pub_repair_cause.py eval $X/t1pub_repair_eval.json $R9/rs1_prep/heldout/T1pub.jsonl \
  "txr1g19=$R9/txr1_eval/meas/runs/sft/episodes_T1pub/txr1_qwen35_9b_g19/*__s{k}.jsonl" \
  "pkb1g18=$R9/pkb1_eval/meas/runs/sft/episodes_T1pub/pkb1_qwen35_9b_g18/*__s{k}.jsonl" \
  "cs3=$R9/rs1_prep/start_ref/cs3/T1pub/*__s{k}.jsonl"
echo "=== eval rc=$?"
/project/community/wxu2/envs/verl/bin/python $X/turn_adv_tok.py $IMPL $R9/txr1 20 $X/turn_adv_tok_txr1_s20.json $X/turn_adv_txr1_s20_K.json $X/turn_adv_txr1_s20_S.json
echo "=== tok rc=$?"
$PY $X/t1pub_repair_cause.py train $X/t1pub_repair_train.json $(seq 1 20)
echo "=== $(date '+%F %T') train rc=$?"

#!/bin/bash
#SBATCH --job-name=turn_adv_ro
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/project/community/wxu2/dopt_b1_9b/exr1_prep/logs/turn_adv_%j.out
# coordinator 12-19 11:45 part C3: rows and mean |A| by turn index from one update's rollout cache (CPU, reads)
# usage: sbatch turn_adv.sbatch IMPL RUN STEP TAG YAML [K_TABLE...]
R9=/project/community/wxu2/dopt_b1_9b; X=$R9/exr1_prep; IMPL=$1; RUN=$2; STEP=$3; TAG=$4; YML=$5; shift 5
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "=== $(date '+%F %T') on $(hostname -s) job $SLURM_JOB_ID $TAG step $STEP"
python3 $X/turn_adv_inputs.py $YML $RUN $STEP $X/turn_adv_$TAG "$@" \
 && /project/community/wxu2/envs/verl/bin/python $X/turn_adv_readout.py $IMPL $RUN $STEP $X/turn_adv_$TAG.json $X/turn_adv_${TAG}_K.json $X/turn_adv_${TAG}_S.json
echo "=== $(date '+%F %T') rc=$?"

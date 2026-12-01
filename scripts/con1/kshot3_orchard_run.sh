#!/bin/bash
#SBATCH -p advanced
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=600G
#SBATCH -t 1-00:00:00
#SBATCH -J kshot3_orch
# kshot3 on one Orchard advanced 4-GPU node (coordinator 12-01): kshot3_orchard.py gen on GPUs 0-1 (vLLM tensor
# parallel 2, hot LoRA reload per update) and kshot3_orchard.py train on GPUs 2-3 (torchrun, 2 ranks), same recipe and
# stop rules as drc. RUN holds t_start, pool/pool.jsonl and the last drc update dir (adapter + optimizer.pt + DONE);
# the loop resumes at the first update without DONE. Env and weights under /project/community/wxu2 (envs/kshot, hf).
# Copy of /project/community/wxu2/kshot3/orchard_run.sh.
set -uo pipefail
W=/project/community/wxu2; R=$W/kshot3; REPO=$W/repo_kshot3; SC=$REPO/scripts/con1; PY=$W/envs/kshot/bin/python
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
ADAPTER_IN=${ADAPTER_IN:?set ADAPTER_IN to the adapter the first Orchard update samples with}; OPT_IN=${OPT_IN:-}
S=/tmp/wxu2_kshot3; mkdir -p $S $R/logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$W/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton
export TORCHINDUCTOR_CACHE_DIR=$S/inductor CUDA_CACHE_PATH=$S/nv VLLM_NO_USAGE_STATS=1 PYTHONPATH=$REPO
echo "$(date '+%F %T') orchard_run START job ${SLURM_JOB_ID:-?} on $(hostname) (repo $(cat $REPO/GIT_COMMIT))" | tee -a $R/LOG.txt
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee -a $R/LOG.txt
[ -e $R/STOP ] && { echo "STOP present in $R: $(cat $R/STOP)"; exit 2; }
CUDA_VISIBLE_DEVICES=2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --standalone \
  --nproc_per_node 2 $SC/kshot3_orchard.py train --run $R --config $REPO/configs/rl/kshot3_drc.yaml \
  --adapter-in $ADAPTER_IN ${OPT_IN:+--opt-in $OPT_IN} > $R/logs/train_${SLURM_JOB_ID:-x}.log 2>&1 &
TRP=$!
CUDA_VISIBLE_DEVICES=0,1 $PY $SC/kshot3_orchard.py gen --run $R --model $MODEL --pool $R/pool/pool.jsonl \
  --adapter-in $ADAPTER_IN --hours ${HOURS:-24} > $R/logs/gen_${SLURM_JOB_ID:-x}.log 2>&1
echo "gen exit $?"; [ -e $R/STOP ] || echo "gen ended without STOP" > $R/STOP
wait $TRP; echo "train exit $?"
echo "$(date '+%F %T') orchard_run END: $(cat $R/STOP)" | tee -a $R/LOG.txt

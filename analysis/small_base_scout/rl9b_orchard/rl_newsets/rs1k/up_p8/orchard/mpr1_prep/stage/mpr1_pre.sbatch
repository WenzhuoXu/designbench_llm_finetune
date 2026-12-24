#!/bin/bash
#SBATCH --job-name=mpr1_pre27b
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --account=ccm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --time-min=01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/project/community/wxu2/dopt_b1_9b/mpr1_pre/logs/%j.out
# Stage 15 mpr1: base-27B re-draws on preempt GPUs, one 27B server a job (draw_pre.py). Separate from the main chain: own directory
# mpr1_pre, its own list mpr1_pre/list.jsonl (the frozen over-cap states). Stop: mpr1_pre/STOP.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/mpr1_pre
SNAP=$R9/cbd1_s1/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
echo "$(date '+%F %T') job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} on $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-?}"
until [ -s $D/list.jsonl ] || [ -e $D/STOP ]; do sleep 20; done          # dispatcher: the frozen list
[ -e $D/STOP ] && { echo "STOP present"; exit 0; }
PY=$W/envs/verl/bin/python
L=/tmp/mpr1_pre_$SLURM_JOB_ID; mkdir -p $L/tmp; trap 'rm -rf $L' EXIT
unset PYTHONPATH LD_LIBRARY_PATH ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV PATH=$NV/bin:$PATH
export PATH=$W/envs/verl/bin:$W/envs/kshot/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TMPDIR=$L/tmp HF_HOME=$L/hf TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor
export VLLM_CACHE_ROOT=$L/vllm CUDA_CACHE_PATH=$L/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$L/xdg FLASHINFER_WORKSPACE_BASE=$L/fi
$PY $D/code/draw_pre.py $SNAP $D/list.jsonl $D $R9/mpr1_build/draws $D/STOP; rc=$?
echo "$(date '+%F %T') draw_pre rc=$rc"

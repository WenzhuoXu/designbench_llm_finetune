#!/bin/bash
#SBATCH -p general
#SBATCH --qos=general_qos
#SBATCH -A ccm
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 00:50:00
#SBATCH -J dopt_tp1_attrib
#SBATCH -o /home/wxu2/envkit/logs/tp1_attrib_%j.out
# Qwen3.8-27B in plain vLLM at TP 1 (gpu_memory_utilization 0.90, max_model_len 4096), the same script three ways:
#   A. the live stack's kshot env, from its restored copy (env_restore_test, a separate tree; the live envs/ is not used)
#   B. the same with the stages' --limit-mm-per-prompt image 0 / video 0
#   C. the dopt_b1 image v3 with image 0 / video 0
set -uo pipefail
W=/project/community/wxu2
R=$W/env_restore_test/20261203
IMG=$W/images/dopt_b1_20261203_v3.sqsh
Q27=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
PYS=$HOME/envkit/chain/vllm_tp1.py
S=/tmp/wxu2_tp1a_$SLURM_JOB_ID
caches() { rm -rf $S; mkdir -p $S/tmp; export TMPDIR=$S/tmp VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton \
  TORCHINDUCTOR_CACHE_DIR=$S/inductor XDG_CACHE_HOME=$S/xdg FLASHINFER_WORKSPACE_BASE=$S/fi HF_HUB_OFFLINE=1 \
  PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1; }
res() { grep -a -E 'VLLM_TP1 OK|REPLY|Model loading took|profile_cudagraph_memory|OOM on device|Engine core initialization failed' $1 \
  | cut -c1-300 | head -6; }
echo "$(date '+%F %T') $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
for v in A B; do
  caches; extra=""; [ $v = B ] && extra=no_mm
  ( unset ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES PYTHONPATH LD_LIBRARY_PATH
    export CUDA_HOME=/usr/local/cuda-13.0 PATH=$R/envs/kshot/bin:/usr/local/cuda-13.0/bin:$PATH
    $R/envs/kshot/bin/python $PYS $Q27 0.90 $extra ) > $HOME/envkit/logs/tp1_attrib_${SLURM_JOB_ID}_$v.log 2>&1
  echo "$(date '+%F %T') ===== $v (restored kshot${extra:+, $extra}): rc $?"; res $HOME/envkit/logs/tp1_attrib_${SLURM_JOB_ID}_$v.log
done
caches
export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility
srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_ON_NODE:-1} --container-image=$IMG \
     --container-mounts=$W:$W,/tmp:/tmp,$HOME:$HOME --no-container-remap-root \
     /opt/dopt/bin/dopt-env bash -c "unset PYTHONPATH LD_LIBRARY_PATH; python $PYS $Q27 0.90 no_mm" \
     > $HOME/envkit/logs/tp1_attrib_${SLURM_JOB_ID}_C.log 2>&1
echo "$(date '+%F %T') ===== C (image v3, no_mm): rc $?"; res $HOME/envkit/logs/tp1_attrib_${SLURM_JOB_ID}_C.log
rm -rf $S

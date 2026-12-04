#!/bin/bash
#SBATCH -p general
#SBATCH --qos=general_qos
#SBATCH -A ccm
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 00:30:00
#SBATCH -J dopt_tp1_reply
#SBATCH -o /home/wxu2/envkit/logs/tp1_reply_%j.out
# Qwen3.8-27B in plain vLLM at TP 1 inside the dopt_b1 image v3, one reply, with max_num_seqs 128 (B1's
# rollout.max_num_seqs; vLLM's default 1024 exceeds the 325 GDN-state blocks that fit at TP 1, jobs 180171/180178/180182)
# and the stages' --limit-mm-per-prompt image 0 / video 0.
set -uo pipefail
W=/project/community/wxu2
IMG=$W/images/dopt_b1_20261203_v3.sqsh
Q27=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
S=/tmp/wxu2_tp1r_$SLURM_JOB_ID; rm -rf $S; mkdir -p $S/tmp
export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility
echo "$(date '+%F %T') $(hostname)"
srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_ON_NODE:-1} --container-image=$IMG \
     --container-mounts=$W:$W,/tmp:/tmp,$HOME:$HOME --no-container-remap-root \
     /opt/dopt/bin/dopt-env bash -c "export TMPDIR=$S/tmp VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton \
       TORCHINDUCTOR_CACHE_DIR=$S/inductor XDG_CACHE_HOME=$S/xdg FLASHINFER_WORKSPACE_BASE=$S/fi HF_HUB_OFFLINE=1; \
       unset PYTHONPATH LD_LIBRARY_PATH; python $HOME/envkit/chain/vllm_tp1.py $Q27 0.90 no_mm seqs=128" > $S/out.log 2>&1
echo "$(date '+%F %T') rc $?"
grep -a -E 'VLLM_TP1 OK|REPLY|Model loading took|Available KV cache|GPU KV cache size|Maximum concurrency|Error' $S/out.log | cut -c1-400 | head -12
cp $S/out.log $HOME/envkit/logs/tp1_reply_${SLURM_JOB_ID}_vllm.log; rm -rf $S

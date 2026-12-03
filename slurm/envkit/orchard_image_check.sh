#!/bin/bash
#SBATCH -p general
#SBATCH --qos=general_qos
#SBATCH -A ccm
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 01:00:00
#SBATCH -J dopt_img_check
#SBATCH -o /home/wxu2/envkit/logs/img_check_%j.out
# Run the dopt_b1 image on one Orchard H100 through pyxis/enroot (Orchard has no apptainer):
# import every package of the B1 stack against its pin, run one flash-attn and one causal-conv1d kernel,
# load Qwen3.8-27B in vLLM at TP1 and generate one reply. The job runs with Orchard's own Slurm environment
# (ROCR_VISIBLE_DEVICES etc. set by Slurm) to show the image drops those variables.
# The image (.sqsh) is fetched from Drive into /project/community/wxu2/images when missing (md5-checked).
set -uo pipefail
W=/project/community/wxu2
STAMP=${STAMP:-20261203}
IMGDIR=${IMGDIR:-$W/images}
IMG=${IMG:-dopt_b1_$STAMP}
SQSH=$IMGDIR/$IMG.sqsh
REL=trace/group/envimg/$IMG
MODEL=${MODEL:-$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0}
T0=$(date +%s)
log() { echo "$(date '+%F %T') [+$(( $(date +%s) - T0 ))s] $*"; }
log "host $(hostname) job ${SLURM_JOB_ID:-x}; gpus $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')"
log "Slurm env: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>} ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-<unset>} GPU_DEVICE_ORDINAL=${GPU_DEVICE_ORDINAL:-<unset>}"
mkdir -p $IMGDIR
for i in $(seq 1 15); do   # submitted early to hold a place in the general queue: wait at most 45 min for the image
  [ -s $SQSH ] && break
  [ -n "$(rclone lsf gdrive:dopt_backup/$REL --include "$IMG.sqsh" --contimeout 30s --timeout 60s 2>/dev/null)" ] \
    && [ -n "$(rclone lsf gdrive:dopt_backup/$REL --include MD5SUMS --contimeout 30s --timeout 60s 2>/dev/null)" ] && break
  log "image not on Drive yet; waiting"; sleep 180
done
if [ ! -s $SQSH ]; then
  log "fetch gdrive:dopt_backup/$REL/$IMG.sqsh"
  rclone copy gdrive:dopt_backup/$REL $IMGDIR --include "$IMG.sqsh" --include MD5SUMS \
     --contimeout 30s --timeout 300s --retries 5 --drive-chunk-size 128M || { log "FAIL fetch"; exit 4; }
  ( cd $IMGDIR && grep "$IMG.sqsh" MD5SUMS | md5sum -c ) || { log "FAIL md5"; exit 4; }
fi
log "image $SQSH ($(du -h $SQSH | cut -f1))"
export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
S=/tmp/wxu2_imgcheck_${SLURM_JOB_ID:-$$}; mkdir -p $S
export TMPDIR=$S VLLM_CACHE_ROOT=$S/vllm TRITON_CACHE_DIR=$S/triton TORCHINDUCTOR_CACHE_DIR=$S/inductor XDG_CACHE_HOME=$S/xdg
srun --ntasks=1 --container-image=$SQSH --container-mounts=$W:$W,/tmp:/tmp,$HOME:$HOME --no-container-remap-root \
  /opt/dopt/bin/dopt-env bash -c 'set -o pipefail; echo "container up: $(cat /opt/dopt/BUILD_INFO)"; nvidia-smi -L;
    python /opt/dopt/check_image.py --gpu --vllm '"$MODEL"' 2>&1 | grep -vE "UserWarning|warnings.warn"'
rc=$?
rm -rf $S
log "END rc=$rc"
exit $rc

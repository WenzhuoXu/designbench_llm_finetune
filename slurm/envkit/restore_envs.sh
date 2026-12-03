#!/bin/bash
# restore_envs.sh: put the B1 software stack back on Orchard from the Drive backup made by orchard_env_archive.sh.
#   envs/kshot, envs/verl, repo_verl (veRL 4f8f090a), plus the env build scripts and the flash-attn 2.8.3 wheel.
#
# Usage:  bash restore_envs.sh [--root DIR] [--stamp STAMP] [--from DIR] [--stage DIR]
#   --root DIR    unpack under DIR (default /project/community/wxu2, i.e. the original absolute paths)
#   --stamp S     backup set gdrive:dopt_backup/orchard/community/env_backup/S (default 20261203)
#   --from DIR    use a local copy of the backup set instead of downloading it from Drive
#   --stage DIR   where the archives are downloaded (default: node-local /tmp on a compute node, else ROOT/.env_stage)
#
# Never overwrites: exits 3 when ROOT/envs/kshot, ROOT/envs/verl or ROOT/repo_verl already exists.
# The venvs carry absolute paths to /project/community/wxu2 (bin/ shebangs, envs/verl's zz_kshot_base.pth, the
# editable veRL install) and envs/kshot/bin/python3.12 links to the host's /usr/bin/python3.12 (Ubuntu 24.04,
# 3.12.3). So they RUN only when ROOT is /project/community/wxu2 on Orchard; any other ROOT is for checking the files.
# Measured on Orchard (see ENV_MANIFEST.md): download + md5 + unpack well inside 30 min.
#
# Exit codes: 0 ok, 2 bad arguments, 3 target exists, 4 download failed, 5 md5 mismatch, 6 unpack failed,
#             7 import check failed (only run when ROOT is the original path).
set -uo pipefail
ORIG=/project/community/wxu2
ROOT=$ORIG; STAMP=20261203; FROM=""; STAGE=""
while [ $# -gt 0 ]; do
  case $1 in
    --root) ROOT=${2%/}; shift 2;;
    --stamp) STAMP=$2; shift 2;;
    --from) FROM=${2%/}; shift 2;;
    --stage) STAGE=${2%/}; shift 2;;
    -h|--help) sed -n '2,20p' "$0"; exit 0;;
    *) echo "unknown argument $1"; exit 2;;
  esac
done
RC=${RCLONE:-rclone}
SRC=gdrive:dopt_backup/orchard/community/env_backup/$STAMP
T0=$(date +%s)
log() { echo "$(date '+%F %T') [+$(( $(date +%s) - T0 ))s] $*"; }

for d in envs/kshot envs/verl repo_verl; do
  [ -e $ROOT/$d ] && { log "ABORT: $ROOT/$d exists; move it aside first (this script never overwrites)"; exit 3; }
done
mkdir -p $ROOT/envs || exit 2

if [ -n "$FROM" ]; then
  STAGE=$FROM
else
  if [ -z "$STAGE" ]; then
    if [ -n "${SLURM_JOB_ID:-}" ] && [ -d /tmp ] && [ "$(df -P /tmp | awk 'NR==2{print $4}')" -gt 30000000 ]; then
      STAGE=/tmp/env_restore_${SLURM_JOB_ID}
    else
      STAGE=$ROOT/.env_stage_$STAMP
    fi
  fi
  mkdir -p $STAGE
  log "download $SRC -> $STAGE"
  $RC copy $SRC $STAGE -l --contimeout 30s --timeout 300s --retries 5 --low-level-retries 20 \
      --transfers 8 --drive-chunk-size 128M --stats 1m --stats-one-line || { log "ABORT: download failed"; exit 4; }
fi
log "md5 check"
( cd $STAGE && md5sum -c --quiet MD5SUMS ) || { log "ABORT: md5 mismatch in $STAGE"; exit 5; }

log "unpack into $ROOT"
pids=()
for a in kshot verl repo_verl; do
  ( zstd -dc -T4 $STAGE/$a.tar.zst | tar --numeric-owner -xpf - -C $ROOT ) & pids+=($!)
done
( zstd -dc $STAGE/envs_buildfiles.tar.zst | tar --skip-old-files -xpf - -C $ROOT ) & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done
[ $bad -eq 0 ] || { log "ABORT: unpack failed"; exit 6; }
mkdir -p $ROOT/envs/wheels && cp -p $STAGE/flash_attn-2.8.3-*.whl $ROOT/envs/wheels/ 2>/dev/null
log "unpacked: $(du -sh $ROOT/envs/kshot $ROOT/envs/verl $ROOT/repo_verl 2>/dev/null | tr '\t\n' ': ')"

if [ "$ROOT" = "$ORIG" ]; then
  log "import check (envs/verl)"
  $ROOT/envs/verl/bin/python - <<'EOF' || { log "import check FAILED"; exit 7; }
import importlib.metadata as md
import torch, vllm, flashinfer, cutlass, fla, transformers, tensordict, flash_attn, accelerate, transfer_queue, verl
print("torch", torch.__version__, "| vllm", vllm.__version__, "| flashinfer", flashinfer.__version__,
      "| cutlass-dsl", md.version("nvidia-cutlass-dsl"), "| fla", fla.__version__,
      "| transformers", transformers.__version__, "| tensordict", tensordict.__version__,
      "| flash-attn", flash_attn.__version__, "| accelerate", accelerate.__version__,
      "| TransferQueue", md.version("TransferQueue"), "| verl", verl.__file__)
EOF
  log "veRL commit $(git -C $ROOT/repo_verl rev-parse --short HEAD)"
else
  log "ROOT is not $ORIG: files restored for inspection only (the venvs reference $ORIG)"
fi
log "RESTORE DONE in $(( $(date +%s) - T0 )) s"

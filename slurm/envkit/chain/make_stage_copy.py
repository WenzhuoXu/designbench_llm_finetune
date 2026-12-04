"""Write $CH/b1_stage_img.sh: the copied b1_stage.sh with the SWITCHOVER.md changes applied (the lines the
coordinator would install), plus three chain-check-only lines: extra Hydra overrides from DOPT_B1_EXTRA, and the
vLLM / XDG / FlashInfer caches under DOPT_CACHE_ROOT so this check shares no cache with the running B1 job."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

BLOCK = r'''W=/project/community/wxu2
# dopt_b1 image (ENV_MANIFEST.md 1.2): run the rest of this stage inside the container, started once
IMG=${DOPT_IMG:-$W/images/dopt_b1_20261203_v3.sqsh}
if [ -z "${DOPT_IMAGE:-}" ]; then
  [ -s $IMG ] || { echo "$(date '+%F %T') [b1] ABORT: image $IMG missing"; exit 9; }
  export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility
  exec srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_ON_NODE:-1} --container-image=$IMG \
       --container-mounts=$W:$W,$HOME:$HOME,/tmp:/tmp,/usr/bin/rclone:/usr/bin/rclone \
       --no-container-remap-root /opt/dopt/bin/dopt-env bash "$0" "$@"
fi
'''

def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit("expected %d occurrence(s) of %r, found %d" % (count, old, n))
    s = s.replace(old, new)

# switch-over (SWITCHOVER.md section 1)
sub("W=/project/community/wxu2\n", BLOCK)
sub("VENV=${VENV:-$W/envs/verl}", "VENV=${VENV:-/opt/dopt}")
sub("unset ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES\n", "")
sub("export PATH=$VENV/bin:$W/envs/kshot/bin:$PATH", "export PATH=$VENV/bin:$PATH")
# chain check only
sub('  mkdir -p $DOPT_B1_CKPT $DOPT_B1_ROLLOUT_DIR\n',
    '  [ -n "${DOPT_B1_EXTRA:-}" ] && extra+=( $DOPT_B1_EXTRA )     # chain check only: reduced batch / 1 GPU\n'
    '  mkdir -p $DOPT_B1_CKPT $DOPT_B1_ROLLOUT_DIR\n')
sub("VLLM_CACHE_ROOT=$W/cache/vllm", "VLLM_CACHE_ROOT=${DOPT_CACHE_ROOT:-$W/cache}/vllm")
sub("XDG_CACHE_HOME=$W/cache/xdg", "XDG_CACHE_HOME=${DOPT_CACHE_ROOT:-$W/cache}/xdg\n"
    '[ -n "${DOPT_CACHE_ROOT:-}" ] && export FLASHINFER_WORKSPACE_BASE=$DOPT_CACHE_ROOT/fi_home   # chain check only')
sub('log "B1 stage on $(hostname)', 'log "image ${DOPT_IMAGE:-none}; nproc $(nproc); ninja $(command -v ninja); nvcc $(command -v nvcc)"\nlog "B1 stage on $(hostname)')
open(dst, "w", newline="\n").write(s)
print("wrote", dst)

# Switching the Orchard chain stages to the dopt_b1 image

For the coordinator session. **Not applied to any running or installed stage.** Install a changed stage the usual
way: write a new file, then temp name + `mv` into `dopt_sft/stages/` *before* the chain starts it. Never edit a
stage script a running job is executing (NFS stale handle).

Image: `/project/community/wxu2/images/dopt_b1_20261203_v3.sqsh` (md5 in `ENV_MANIFEST.md` 1.2). After a wipe,
fetch it again:

```bash
rclone copy gdrive:dopt_backup/trace/group/envimg/dopt_b1_20261203_v3 /project/community/wxu2/images \
  --include dopt_b1_20261203_v3.sqsh --include MD5SUMS --contimeout 30s --timeout 300s
cd /project/community/wxu2/images && grep sqsh MD5SUMS | md5sum -c
```

The pattern: the stage script re-starts itself inside the container once (pyxis `srun` inside the chain job; the
step gets all of the job's GPUs, CPUs and memory), and everything after that line runs in the image. The chain's
USR1 file, `trigger.json`, `STOP_REQUEST` and the solver bundle keep working because `/project/community/wxu2`,
`$HOME` and `/tmp` are mounted at the same paths; `/usr/bin/rclone` is mounted for the pool fetch and gbk.sh.

## 1. `dopt_b1/impl/scripts/b1_stage.sh` (installed as `dopt_sft/stages/40_b1.sh`)

**Add** right after the line `W=/project/community/wxu2`:

```bash
# dopt_b1 image (ENV_MANIFEST.md 1.2): run the rest of this stage inside the container, started once
IMG=${DOPT_IMG:-$W/images/dopt_b1_20261203_v3.sqsh}
if [ -z "${DOPT_IMAGE:-}" ]; then
  [ -s $IMG ] || { echo "$(date '+%F %T') [b1] ABORT: image $IMG missing"; exit 9; }
  export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility
  exec srun --ntasks=1 --container-image=$IMG \
       --container-mounts=$W:$W,$HOME:$HOME,/tmp:/tmp,/usr/bin/rclone:/usr/bin/rclone \
       --no-container-remap-root /opt/dopt/bin/dopt-env bash "$0" "$@"
fi
```

**Change**

| line now | becomes |
|---|---|
| `VENV=${VENV:-$W/envs/verl}` | `VENV=${VENV:-/opt/dopt}` (so `VPY=/opt/dopt/bin/python`) |
| `unset ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES` | delete (the image's `dopt-env` drops them; keeping the line is harmless) |
| `export PATH=$VENV/bin:$W/envs/kshot/bin:$PATH` | `export PATH=$VENV/bin:$PATH` (ninja is on the image's PATH) |

Unchanged: `NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV ...` (inside the container this is the
image's CUDA 13.0 toolkit), the TransferQueue import check (TransferQueue 0.1.11 is in the image), the vLLM
`compilation_config.pass_config` in `configs/b1.yaml` (same vLLM 0.29.0, so the TP>1 fix still applies),
`source $B/env.sh` and the bundle python (`DOPT_PYTHON`) for the harness workers.

## 2. Measurement stage `dopt_sft/pending/30_measure_sft.sh` (and `stages/10_base_orchard.sh` if it is re-run)

**Add** the same block after `W=/project/community/wxu2` (use `[cs1]` or `[base]` in the message).

**Change**

| line now | becomes |
|---|---|
| `VPY=$W/envs/kshot/bin/python                  # vLLM 0.29.0` | `VPY=/opt/dopt/bin/python                     # vLLM 0.29.0 (dopt_b1 image)` |

Unchanged: the vLLM server subshell `( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$G PATH=$(dirname $VPY):$PATH ...`
(the image check ran vLLM with exactly these two variables unset), `HPY=$DOPT_PY`, the adapter and model paths.

## 3. What changes for the run

- Same versions as the live layered env for every distribution it imports (the image installs the live env's
  effective freeze with `--no-deps`); plus causal-conv1d 1.7.0, so transformers' Qwen3.5 GDN short conv uses the
  CUDA kernel instead of the torch conv1d fallback in the trainer's forward/backward.
- Container start: CONTAINER_START (measured by `orchard_image_check.sh`), once per stage start.
- Rolling back: start the stage without the block and with the old `VENV`/`VPY` lines (the live envs stay as they are).

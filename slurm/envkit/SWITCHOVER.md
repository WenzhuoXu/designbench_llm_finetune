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
step gets all of the job's GPUs and memory, and `--cpus-per-task` gives it all of the job's CPUs, which the
harness solvers need), and everything after that line runs in the image. The chain's USR1 file, `trigger.json`,
`STOP_REQUEST` and the solver bundle keep working because `/project/community/wxu2`, `$HOME` and `/tmp` are mounted
at the same paths; `/usr/bin/rclone` is mounted for the pool fetch and gbk.sh.

These exact lines are what the one-GPU chain check ran (`slurm/envkit/chain/make_stage_copy.py` applies them to a
copy of `b1_stage.sh`; ENV_MANIFEST.md 1.3 has its result).

## 1. `dopt_b1/impl/scripts/b1_stage.sh` (installed as `dopt_sft/stages/40_b1.sh`)

**Add** right after the line `W=/project/community/wxu2`:

```bash
# dopt_b1 image (ENV_MANIFEST.md 1.2): run the rest of this stage inside the container, started once
IMG=${DOPT_IMG:-$W/images/dopt_b1_20261203_v3.sqsh}
if [ -z "${DOPT_IMAGE:-}" ]; then
  [ -s $IMG ] || { echo "$(date '+%F %T') [b1] ABORT: image $IMG missing"; exit 9; }
  export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility
  exec srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_ON_NODE:-1} --container-image=$IMG \
       --container-mounts=$W:$W,$HOME:$HOME,/tmp:/tmp,/usr/bin/rclone:/usr/bin/rclone \
       --no-container-remap-root /opt/dopt/bin/dopt-env bash "$0" "$@"
fi
```

**Change**

| line now | becomes |
|---|---|
| `VENV=${VENV:-$W/envs/verl}` | `VENV=${VENV:-/opt/dopt}` (so `VPY=/opt/dopt/bin/python`) |
| `unset ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES` | delete (the image drops them in every python process; keeping the line is harmless) |
| `export PATH=$VENV/bin:$W/envs/kshot/bin:$PATH` | `export PATH=$VENV/bin:$PATH` (ninja and nvcc are on the image's PATH) |

Unchanged: `NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV ...` (inside the container this is the
image's CUDA 13.0 toolkit), the TransferQueue import check (TransferQueue 0.1.11 is in the image), `source $B/env.sh`
and the bundle python (`DOPT_PYTHON`) for the harness workers, `VERL_LOGGING_LEVEL=INFO`.

## 2. Measurement stage `dopt_sft/pending/30_measure_sft.sh` (and `stages/10_base_orchard.sh` if it is re-run)

**Add** the same block after `W=/project/community/wxu2` (use `[cs1]` or `[base]` in the message).

**Change**

| line now | becomes |
|---|---|
| `VPY=$W/envs/kshot/bin/python                  # vLLM 0.29.0` | `VPY=/opt/dopt/bin/python                     # vLLM 0.29.0 (dopt_b1 image)` |

Unchanged: the vLLM server subshell `( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$G PATH=$(dirname $VPY):$PATH ...`
(the image check ran vLLM with exactly these two variables unset), `HPY=$DOPT_PY`, the adapter and model paths.

## 3. Run settings from the 12-03 start attempts (keep them; the image does not replace them)

They live in the B1 package (`dopt_b1/impl`), which the switch-over leaves as it is:

| fault on 12-03 | setting | where |
|---|---|---|
| training OOM on logits (12.6 GiB for `logits / temperature` at 32,768 tokens per GPU × 248k vocab, on top of 57 GiB) | `actor_rollout_ref.model.use_fused_kernels: true`, `fused_kernel_options.impl_backend: triton` | `configs/b1.yaml` |
| vLLM wake-up OOM after the first training step | `actor_rollout_ref.rollout.gpu_memory_utilization: 0.75` (was 0.9) | `configs/b1.yaml` |
| a failed sync lost the rollout (47 min) and the training step (80 min) | rollout written to `$RUN/rollout_cache/` before training and reused on restart; checkpoint and `trigger.json` saved before the weight sync | `dopt_rl/trainer.py` (`_save_rollout_cache`, `on_step_end`) |
| vLLM fusion pass fails in FlashInfer's JIT at TP > 1 | `rollout.engine_kwargs.vllm.compilation_config.pass_config: {fuse_allreduce_rms: false, enable_sp: false, fuse_gemm_comms: false}` | `configs/b1.yaml` |

The environment faults of the same day (ROCR variables, accelerate 1.11, `cutlass` behind a layered `.pth`, ninja not
on PATH) are fixed inside the image (ENV_MANIFEST.md 1.3).

## 4. What changes for the run

- Same versions as the live layered env for every distribution it imports (the image installs the live env's
  effective freeze with `--no-deps`); plus causal-conv1d 1.7.0, so transformers' Qwen3.5 GDN short conv uses the
  CUDA kernel instead of the torch conv1d fallback in the trainer's forward/backward.
- Container start: 18-21 s per stage start (pyxis/enroot from the 5.4 GB sqsh on `/project/community`; chain check,
  job 180171). The re-entry runs `bash "$0"`, so `$0` must be a path the container sees: `chain.sh` runs each stage as
  `bash $D/stages/<NN>_*.sh` under `/project/community/wxu2`, which is mounted. A stage submitted directly with
  `sbatch` would have `$0` in Slurm's spool directory: give it the absolute script path instead.
- Rolling back: start the stage without the block and with the old `VENV`/`VPY` lines (the live envs stay as they are).

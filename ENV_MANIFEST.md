# ENV_MANIFEST: software environments and model weights of the dopt project

State on 2026-12-03. Covers Orchard, trace and drc. Bridges-2 is gone (11-16) and is not listed.
Build, backup, restore and check scripts for the B1 stack are in [`slurm/envkit/`](slurm/envkit/).
A copy of this file is on Drive at `gdrive:dopt_backup/ENV_MANIFEST.md`.

## Storage rules behind this manifest

| place | wiped / limit | consequence |
|---|---|---|
| Orchard `/project/community/wxu2` | emptied every two weeks (last 11-30, next about **12-14**) | every env, image and weight copy here is a working copy; the durable copy is on Drive |
| Orchard `/home/wxu2` | 25 GB hard quota, about 3 GB free on 12-03 | scripts and the restore kit only (`~/envkit`); no image fits |
| trace `/trace/scratch/biosimmlab/wxu2` | purged; full on 12-03 | no new large files |
| trace `/trace/group/biosimmlab/wxu2` | not purged; about 210 GB free on 12-03 | cluster copy of the dopt_b1 image (`envimg/`) |
| trace `/trace/home/wxu2` | 25 GB hard quota | scripts only (`~/envimg/kit`) |
| drc `/storage` | 1.8 TB, 100% full (9.9 GB free on 12-03); `/` 98% | nothing new fits |
| Drive `gdrive:dopt_backup/` | rclone remote `gdrive:`; `~/bin/gbk.sh SRC REL keep\|rm` md5-checks every copy and logs it in `LEDGER_<host>.tsv` | the durable copy of everything below |

---

## 1. Orchard (Ubuntu 24.04.5, H100 80GB, CUDA 13.0 at `/usr/local/cuda-13.0`, `/usr/bin/python3.12` = 3.12.3, no apptainer: enroot + pyxis)

### 1.1 B1 stack, live (what job 179847 runs today)

| path | what | key versions |
|---|---|---|
| `/project/community/wxu2/envs/kshot` | python 3.12 venv, built 12-01 by `envs/setup_kshot.sh` from drc's `vllm_drc` freeze (`envs/freeze_vllm_drc.txt`). Used directly by the vLLM measurement stages (`dopt_sft/stages/10_base_orchard.sh`, `pending/30_measure_sft.sh`: `VPY=$W/envs/kshot/bin/python`) | torch 2.13.0+cu130, vLLM 0.29.0, flashinfer-python 0.6.18, nvidia-cutlass-dsl 4.6.2, flash-linear-attention 0.5.2, nvidia-nccl-cu13 2.29.7, transformers 5.17.0, peft 0.21.0, accelerate 1.11.0, triton 3.7.1, pip CUDA 13 toolkit (nvcc 13.4.92) |
| `/project/community/wxu2/envs/verl` | venv **layered on kshot**: own site-packages first, then kshot's through `zz_kshot_base.pth`. Built 12-02 by `envs/build_verl_env.sh` + `envs/build_flash_attn.sh`; TransferQueue by `dopt_b1/impl/scripts/install_deps.sh`. Used by B1 (`dopt_b1/impl/scripts/b1_stage.sh`: `VENV=$W/envs/verl`) | veRL 0.10.0.dev0 editable from `repo_verl`, transformers 5.12.1, tokenizers 0.22.2, accelerate 1.16.0, tensordict 0.10.0, TransferQueue 0.1.11, flash-attn 2.8.3, ray 2.60.1, peft 0.21.0 (from kshot) |
| `/project/community/wxu2/repo_verl` | veRL checkout, clean at `4f8f090af34bb5962e78dccb0f061a5dd52df13d` (2026-10-26). Its `uv.lock` pins the same stack: vLLM 0.29.0, torch 2.13.0+cu130, transformers 5.12.1, flashinfer 0.6.18, flash-attn 2.8.3, tensordict 0.10.0, TransferQueue 0.1.11, cutlass-dsl 4.6.2, fla 0.5.2 (accelerate 1.14.0 there) | |

**Patches in the live stack and why**

| patch | where | why |
|---|---|---|
| `zz_kshot_base.pth` holds `import site; site.addsitedir('<kshot site-packages>')` (was a plain path line until 12-03 15:09) | `envs/verl/lib/python3.12/site-packages/` | a plain path line does not process kshot's own `.pth` files; nvidia-cutlass-dsl's `.pth` is what makes `import cutlass` work, and vLLM's FlashInfer GDN prefill on H100 needs it |
| accelerate 1.16.0 in envs/verl (12-03 14:58) | envs/verl | kshot's accelerate 1.11.0 passes transformers 5.12's `_is_hf_initialized` into `Parameter.__new__` and the actor init fails |
| transformers 5.12.1 in envs/verl over kshot's 5.17.0 | envs/verl | veRL 4f8f090a requires `transformers>=5.5.3,!=5.6.0,<5.13` (setup.py) |
| tensordict 0.10.0 | envs/verl | veRL requires `tensordict>=0.8.0,<=0.10.0,!=0.9.0`; the first build pulled 0.15.6 (`envs/build_verl_env.log`) |
| TransferQueue 0.1.11 installed `--no-deps`, every other distribution pinned by a constraints file | envs/verl (`install_deps.sh`) | veRL V1 imports `transfer_queue` (`trainer_base.py:30`, `agent_loop_tq.py:25`) |
| flash-attn 2.8.3 built from source (sm_90, `MAX_JOBS=12`, `--no-build-isolation`, CUDA_HOME `/usr/local/cuda-13.0`); took hours | envs/verl (`build_flash_attn.sh`) | no PyPI wheel for torch 2.13 + cu130; veRL's remove-padding path for the full-attention layers uses it. The wheel is kept in the backup set |
| `unset ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES` | `dopt_b1/impl/scripts/b1_stage.sh` | Orchard's Slurm sets these AMD variables on NVIDIA nodes; veRL's worker (`single_controller/base/worker.py:267`) refuses ROCR next to CUDA |
| `PATH=$VENV/bin:$W/envs/kshot/bin:$PATH` | `b1_stage.sh` | FlashInfer JIT-compiles with ninja, which lives in kshot's bin |
| `CUDA_HOME=/usr/local/cuda-13.0` (the node's toolkit, not kshot's pip nvcc 13.4) | `b1_stage.sh`, kshot3 scripts | the pip nvcc 13.4 clashes with the 13.0 headers (job 178571) |
| vLLM `compilation_config.pass_config: {fuse_allreduce_rms: false, enable_sp: false, fuse_gemm_comms: false}`, `enforce_eager: false` | `dopt_b1/impl/configs/b1.yaml:146-150` | at TP>1 on H100 the O2 `fuse_allreduce_rms` pass fails in FlashInfer's JIT; `VLLM_ALLREDUCE_USE_FLASHINFER=0` does not avoid it. Eager mode stays off (146 vs ~25-30 ms/step) |
| no causal-conv1d | kshot / verl | transformers' Qwen3.5 GatedDeltaNet short conv falls back to a torch conv1d. The image below adds causal-conv1d 1.7.0 |

**Backup and restore (live stack)**

- Archive set `gdrive:dopt_backup/orchard/community/env_backup/20261203/` (made by `slurm/envkit/orchard_env_archive.sh`, Orchard job 180100, gbk.sh md5 check; working copy `/project/community/wxu2/env_backup/20261203/`):

  | file | size | md5 |
  |---|---|---|
  | `kshot.tar.zst` | 3.5 GB (3,520,970,753 B) | `e53dd0b4043c9a4945bbc739686c9c79` |
  | `verl.tar.zst` | 264 MB | `3c22906adb66d892f7484978e709a933` |
  | `repo_verl.tar.zst` | 58 MB | `d5ffb72f1d4a268c80b12e07dc9c2fa0` |
  | `envs_buildfiles.tar.zst` (envs/*.sh, *.txt incl. `freeze_vllm_drc.txt`, *.py, *.log, the old `.pth`, envs/hfdl, envs/dsv4) | 16 MB | `da1dc7a9c17ddece14ee8e53e8e3ebe8` |
  | `flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl` | 62 MB | `bf4a903e27622430780c725f64a53b2a` |
  | `freeze_kshot.txt`, `freeze_verl_own.txt`, `freeze_verl_effective.txt` (what the layered env actually imports, with location), `VERL_COMMIT`, `zz_kshot_base.pth.live`, `restore_envs.sh`, `README.txt` | small | |

- Restore: `bash ~/envkit/restore_envs.sh` (also in the archive set and at `slurm/envkit/restore_envs.sh`). Downloads the set, checks md5, unpacks the three trees in parallel to the **same absolute paths**, then imports every package from envs/verl. It refuses to overwrite existing trees. The venvs only run at `/project/community/wxu2` on an Ubuntu 24.04 host (kshot's python links to `/usr/bin/python3.12`; shebangs, the `.pth` and the editable veRL hold absolute paths). Measured on 12-03 (Orchard job 180106, `slurm/envkit/orchard_restore_trial.sh`, restored from Drive into the scratch root `/project/community/wxu2/env_restore_test/20261203`): **817 s end to end** (download 51 s, md5 6 s, unpack 13 min on `/project/community`), and `tar --compare` of every restored file against the archives found **0 differing entries** in kshot, verl and repo_verl. The import check at the end of the script runs only at the original root, so it was not exercised (the live envs were not to be touched).

### 1.2 dopt_b1 image (replacement for 1.1: one self-contained stack, no layering)

| item | value |
|---|---|
| recipe | [`slurm/envkit/dopt_b1.def`](slurm/envkit/dopt_b1.def), built by [`slurm/envkit/trace_build_image.sh`](slurm/envkit/trace_build_image.sh) on trace (apptainer 1.5.5 `--fakeroot`, job 776692, 18 min; `IMG=dopt_b1_20261203_v3 sbatch trace_build_image.sh`) |
| base | the published `vllm/vllm-openai:v0.29.0`, pinned by digest `sha256:082ca6f035279109041ffd3fe0695cb568b29bc580b35c4f297a66a08b216c1b` (CUDA 13.0.2, python 3.12, torch 2.13.0+cu130, flashinfer 0.6.18). veRL's published images do not match: `verlai/verl:vllm024.*` is vLLM 0.24 / torch 2.11, and `verlai/verl:uv.cu130` is a moving tag that ships a uv wheel cache, not an environment |
| contents | one site-packages (`/usr/local/lib/python3.12/dist-packages`, Ubuntu 24.04 python 3.12.3 as on the Orchard host) holding exactly the live stack: every distribution the live envs/verl imports at its live version (247 pins from `freeze_verl_effective.txt`, installed `--no-deps`; the build fails if any installed version differs from its pin), Orchard's flash-attn 2.8.3 wheel, veRL 4f8f090a editable at `/opt/verl`; plus causal-conv1d 1.7.0 built for sm_90. The 45 pip distributions of the vLLM image that the live stack lacks are removed (`/opt/dopt/removed_from_base.txt`: flashinfer-jit-cache, flashinfer-cubin, DeepEP, nixl, mooncake, lmcache, cupy, runai streamer, timm, modelscope, cloud SDKs, pytest). `pip check` reports the same two items as the live env (veRL wants pylatexenc; virtualenv wants packaging ≥ 26.3) |
| env baked in | `ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES` are dropped three ways: `00_dopt_drop_amd_env.pth` in site-packages pops them at every python start (the one that works under `apptainer exec`, which does not apply an `unset` in `%environment` to host variables, and under pyxis, which ignores `%environment`), `/opt/dopt/bin/dopt-env` unsets them in bash, and `%environment`. Also `PYTHONNOUSERSITE=1`, `CUDA_HOME=/usr/local/cuda`; `/etc/environment` carries `NVIDIA_VISIBLE_DEVICES=all`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility` for enroot's GPU hook; stable interpreter `/opt/dopt/bin/python` |
| records inside | `/opt/dopt/freeze_image.txt`, `/opt/dopt/freeze_live_verl_effective.txt`, `/opt/dopt/freeze_base_vllm_image.txt`, `/opt/dopt/pip_check.txt`, `/opt/dopt/BUILD_INFO` |
| files | `dopt_b1_20261203_v3.sif` 5.4 GB (5,400,338,432 B), md5 `5f856880226d8daa656aede8ec203470`; `dopt_b1_20261203_v3.sqsh` (its squashfs partition, for pyxis) 5.4 GB, md5 `1c3b3399606fe4214387606c3438f4b8`; plus `dopt_b1.def`, `dopt-env`, `check_image.py`, `pins.txt`, `freeze_image.txt`, `BASE_DIGEST`, `MD5SUMS` |
| where | Drive `gdrive:dopt_backup/trace/group/envimg/dopt_b1_20261203_v3/` (sif + sqsh + def + freezes); trace `/trace/group/biosimmlab/wxu2/envimg/out/dopt_b1_20261203_v3/` (not purged); Orchard run copy `/project/community/wxu2/images/dopt_b1_20261203_v3.sqsh` (wiped with community; re-fetched by `orchard_image_check.sh` or `rclone copy`). Neither `$HOME` has room (Orchard 3 GB free, trace home near its 25 GB quota) |
| run on Orchard | pyxis: `export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility; srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_ON_NODE} --container-image=$W/images/dopt_b1_20261203_v3.sqsh --container-mounts=$W:$W,$HOME:$HOME,/tmp:/tmp --no-container-remap-root /opt/dopt/bin/dopt-env python ...` (`--cpus-per-task` gives the step all of the job's CPUs; the harness solvers run in it) |
| run with apptainer (trace) | `apptainer exec --nv dopt_b1_20261203_v3.sif python ...` |
| GPU scope | flash-attn and causal-conv1d are compiled for sm_90 only: H100 (Orchard). Not for drc's RTX 4000 Ada (sm_89) / RTX PRO 6000 (sm_120) or trace's A40 (sm_86) |
| check on Orchard | `slurm/envkit/chain/orchard_chain_check.sh` (general, 1 H100; section 1.3): the B1 stage through the switch-over, one-GPU chain on Qwen3.5-9B, passed (job 180171). Imports against the pins, causal-conv1d (max abs diff 0.030 vs torch conv1d in bf16) and flash-attn kernels, NCCL 2.29.7 passed. Qwen3.8-27B in plain vLLM at TP 1 replies with `max_num_seqs` 128 (job 180187); FlashInfer JIT with ninja passes (180183). Section 1.3 |
| switch-over | [`slurm/envkit/SWITCHOVER.md`](slurm/envkit/SWITCHOVER.md) |
| earlier builds `dopt_b1_20261203` (v1) and `_v2` (superseded) | v1: the vLLM image sets `UV_OVERRIDE=/etc/uv-overrides.txt`, which kept nvidia-nccl-cu13 at 2.30.7 against the live 2.29.7, and `apptainer exec` kept the host's `ROCR_VISIBLE_DEVICES` (an `unset` in `%environment` does not apply to inherited variables). On an Orchard H100 (job 180101), Qwen3.8-27B in plain vLLM at TP 1 ran out of GPU memory in vLLM's CUDA-graph memory profiling (free 384 MB at the 402 MB request), and the OOM surfaced as "torch_call_dispatcher aten::new_empty API call failed"; v3 shows the identical OOM at that setting (section 1.3), so it says nothing about v1's packages. v2 fixed NCCL and the variables but still carried the vLLM image's prebuilt FlashInfer kernels and other extras; it never ran on a GPU. Both were deleted on 12-03 from trace `envimg/out/` and from Drive (`rclone purge`, so in Drive's trash for 30 days); ledger rows `deleted` in `LEDGER_trace.tsv`. The v1 sqsh on Orchard (`/project/community/wxu2/images/dopt_b1_20261203.sqsh`) stays until the wipe |

### 1.3 B1 start attempts on 12-03: every fault and where the image or the switch-over covers it

B1 took 5+ hours of 4×H100 on 12-03 without a kept optimizer step: seven start attempts, each fault surfacing only when
the run first reached that stage (coordinator's record, 12-03 20:10).

| # | fault | cause | covered by |
|---|---|---|---|
| 1 | veRL's worker refuses to start | Orchard's Slurm sets `ROCR_VISIBLE_DEVICES`, `GPU_DEVICE_ORDINAL`, `HIP_VISIBLE_DEVICES`; `single_controller/base/worker.py:267` raises when ROCR is set next to `CUDA_VISIBLE_DEVICES` | image: `00_dopt_drop_amd_env.pth` (every python process, also Ray workers), `/opt/dopt/bin/dopt-env`, `%environment` |
| 2 | weight load fails (`_is_hf_initialized` passed into `Parameter.__new__`) | accelerate 1.11 with transformers 5.12 | image: accelerate 1.16.0 pinned (build fails on any pin mismatch) |
| 3 | `import cutlass` fails in vLLM's FlashInfer GDN prefill on H100 | the layered venv's plain `.pth` path line does not run the base env's own `.pth` hooks; `nvidia_cutlass_dsl` adds `cutlass` that way | image: one site-packages, no layering; nvidia-cutlass-dsl 4.6.2's `.pth` sits in it |
| 4 | FlashInfer JIT at vLLM start: `FileNotFoundError: 'ninja'` | ninja only in `envs/kshot/bin`, not on PATH | image: `/usr/local/bin/ninja` 1.13.2 and `/usr/local/cuda/bin/nvcc` 13.0 on the image PATH; `dopt-env` under pyxis resets PATH to the image's PATH; the switch-over only prepends. B1's failing JIT module builds in the image (job 180183, below) |
| 5 | Colab: `pip install vllm` gives vLLM 0.34 / torch 2.14, not the pin | no pinned env outside Orchard/drc (`analysis/colab_infra/README.md`) | not covered: Colab runs no containers; a Colab env would install `/opt/dopt/pins.txt` (in the image and next to the sif on Drive) with `--no-deps`. Not built or measured |
| 6 | training OOM on logits | 32,768 tokens per GPU (Ulysses SP 4 over a 131,072-token micro-batch) × 248k vocab: 12.6 GiB for `logits / temperature` alone, on top of 57 GiB | run setting, `configs/b1.yaml`: `actor_rollout_ref.model.use_fused_kernels: true`, `fused_kernel_options.impl_backend: triton` (step then held 76-80 GB per GPU) |
| 7 | vLLM wake-up OOM after the first training step | vLLM re-takes its start-up KV size at wake-up; the trainer leaves memory on each GPU after a step (amount not measured) | run setting, `b1.yaml`: `rollout.gpu_memory_utilization: 0.75` (63.8 GB per GPU at start, 80.3 at 0.9); `VERL_LOGGING_LEVEL=INFO` prints veRL's memory lines around the sync |
| 8 | a failed sync lost the 47-min rollout and the 80-min training step | nothing on disk before the sync | trainer (`dopt_rl/trainer.py`, 12-03): rollout written to `run1/rollout_cache/` before training and reused on restart; checkpoint and `trigger.json` saved before the weight sync |

Items 6-8 are in the B1 package (`dopt_b1/impl`) itself; the switch-over keeps them unchanged (SWITCHOVER.md section 3).

**Chain check** (`slurm/envkit/chain/`, Orchard general, 1 H100): the real B1 stage script with the switch-over lines
applied (container re-entry through `srun --container-image` included), the real entry `python -m dopt_rl.trainer`
with `configs/b1.yaml`, reduced to 1 GPU (TP 1, SP 1) and 4 prefixes × 4 siblings per update on an 8-prefix pool
(two shortest-prompt `initial` prefixes per family T1-T4 from `pool_v1`). Model: **Qwen/Qwen3.5-9B** @ c2022362
(`Qwen3_5ForConditionalGeneration`, vocab 248,320, the class of Qwen3.8-27B); the 27B cannot be trained on one H100
(fp32 FSDP master weights alone ~108 GB). Per-GPU load is close to B1's: vLLM holds 18 GB of bf16 weights at TP 1
(B1: 13.5 GB at TP 4), FSDP 36 GB fp32 (B1: 27 GB per GPU), the same 32,768 tokens per GPU per micro-batch and the
same `gpu_memory_utilization` 0.75. Run A: FSDP load, vLLM in sleep mode, update 1 (rollout with the solver harness,
rollout cache, fused-kernel training step, trigger, checkpoint, weight sync with wake-up), update 2 on the synced
weights (checkpoint, sync). Run B: the stage again, resume from update 2's checkpoint, update 3. Caches (vLLM, XDG,
FlashInfer JIT) are the job's own.

**Result (job 180171, orchard-community-3, 12-03 20:30-21:07, 37 min): run A and run B both exit 0.**

| stage | run A (fresh) | run B (resume) |
|---|---|---|
| container start (`srun --container-image`, 5.4 GB sqsh) to the first stage line inside | 18 s | 21 s |
| stage start to trainer config (Ray up) | 42 s | 42 s |
| FSDP load of the 9B (fp32, 35.7 GB allocated) | 15 s (done 2 min after launch) | 13 s |
| vLLM server up: weights 3 s, CUDA graphs, FlashInfer autotune | 2.1 min | 1.4 min (torch.compile cache of run A) |
| launch to the first rollout (incl. the initial weight sync, vLLM asleep/awake) | 7.3 min | 4.5 min to the checkpoint load |
| checkpoint load (LoRA-only 496 keys, optimizer, rng, lr scheduler; "setting global step to 2") | — | 17 s |
| update: rollout (`timing_s/gen`) | 110 s / 96 s (updates 1 / 2) | 110 s (update 3) |
| update: fused-kernel training step (`update_actor`; 19 / 20 / 16 rows trained) | 231 s / 121 s | 83 s |
| update: checkpoint save (before the sync) | 46 s / 39 s | 40 s |
| update: weight sync with vLLM wake-up (`update_weights`) | 58 s / 55 s | 56 s |
| update total (`timing_s/step`) | 466 s / 312 s | 308 s |
| whole run | 20.8 min | 11.5 min |

- Faults 1, 2, 3, 6, 7, 8 did not occur. Slurm set `ROCR_VISIBLE_DEVICES=0` / `GPU_DEVICE_ORDINAL=0` on the host;
  veRL's workers started in the image without the stage's `unset` line. FSDP weight load and the fresh LoRA worked
  (accelerate 1.16). vLLM used FlashInfer's GDN prefill kernel on the H100. The fused-kernel step peaked at 52.4 GB
  allocated / 54.2 GB reserved. The three wake-ups at 0.75 peaked at 72.4 GB (run A) and 72.7 GB (run B) on the
  80 GB GPU; host memory used by the actor process was 98-107 GB. `trigger.json` and the step-1 checkpoint were
  written at 20:48:04, before that update's sync; `rollout_cache/gpg_step<N>.pt` was written each update.
- The solver bundle runs inside the image: its python (3.11.18, numpy 2.4.6, scipy 1.17.1), ngspice, XFOIL and
  the SLIC binaries find all their libraries; the harness workers solved and scored every session (per-call reward
  mean 0.15 / 0.02 / 0.02, invalid fraction 0.28 / 0.25 / 0.18 for the base model at updates 1-3).
- The pyxis step got all 32 CPUs of the job (`nproc` 32 before `env.sh`; the stage's own `nproc` line prints 1
  because the bundle's `env.sh` sets `OMP_NUM_THREADS=1`).
- Fault 4 (ninja) was not reached: at TP 1 FlashInfer JIT-built no kernel (`flashinfer_jit.log`: autotune only).
  B1's 15:15 crash came from vLLM's FlashInfer all-reduce (`trtllm_mnnvl_ar`, `flashinfer/jit/cpp_ext.py:370
  run_ninja`), which runs only at TP > 1. The same call in the image on an H100 with an empty FlashInfer cache
  (`slurm/envkit/chain/orchard_ninja_jit_check.sh`, job 180183: `get_trtllm_mnnvl_comm_module()`) built and loaded
  `trtllm_mnnvl_comm.so` in 51 s with `/usr/local/bin/ninja` 1.13.2 and `/usr/local/cuda/bin/nvcc` from the image's
  PATH (`dopt-env`: `/opt/dopt/bin:/usr/local/cuda/bin:...:/usr/local/bin:...`).
- The measurement stage's own vLLM server (TP 2, max-model-len 131072, 0.90, max-num-seqs 30, LoRA enabled) in the
  image is queued on preempt (`orchard_tp2_server_check.sh`, job 180179, estimated start 12-05; log
  `~/envkit/logs/tp2_check_180179.out`); not run yet.

**Not covered by the chain check:** the 27B at B1's sizes (TP 4 vLLM, Ulysses SP 4, 131,072-token micro-batches,
4-GPU NCCL), so the per-GPU memory margins of faults 6 and 7 at B1's scale are not measured; pair mode (the trigger
line is 0, so GPG continued); reuse of a rollout cache after a crash (no crash happened); the chain's USR1 / exit 75
stop and `STOP_REQUEST`; rows near the 131,072-token limit (here prompts ≤ 13.6k tokens, responses ≤ 9k).

**Qwen3.8-27B in plain vLLM at TP 1, one reply** (`slurm/envkit/chain/vllm_tp1.py`): passes in the image with
`max_num_seqs` 128 and the stages' `limit_mm_per_prompt` image 0 / video 0 at `gpu_memory_utilization` 0.90 (job
180187: load 184 s, KV cache 17.3 GiB = 164,295 tokens, 133-token reply in 3 s). With vLLM's default
`max_num_seqs` 1024 it fails, in the image and in the live stack alike: Qwen3.8-27B is a hybrid GDN model, each
decoding sequence needs one GDN-state (Mamba) cache block, and only 325 fit at TP 1. With the vision encoder
profiled, this surfaces as an OOM in `profile_cudagraph_memory` (free 378 MB) and then "torch_call_dispatcher
aten::new_empty API call failed" (jobs 180101 v1, 180171 v3 at 0.90; 180178 v3 at 0.85; 180182 the restored live
kshot env at 0.90). With `limit_mm_per_prompt` 0 it is the plain error "max_num_seqs (1024) exceeds available Mamba
cache blocks (325)" (job 180182, live kshot env and v3). B1 sets `rollout.max_num_seqs: 128`, the measurement
stages `--max-num-seqs 30`.

### 1.4 Other Orchard environments

| path | what / used by | versions, notes | backup / rebuild |
|---|---|---|---|
| `/project/community/wxu2/dopt/solvers` | dopt solver bundle **v1** + glibc overlay (`BUILD.json` tag v1, built 12-03 00:23 on trace02): `source env.sh` gives `DOPT_PY`/`DOPT_PYTHON` (the harness and harness workers' python), ngspice 44.2, XFOIL 6.99, sky130A (volare c6d73a35), SLIC env, AnalogGym 0a9d1390. Used by B1 and the measurement stages | conda-pack of trace's `dopt/envs/dopt` + transformers 5.25.1, tokenizers 0.23.3, jinja2 3.1.6. ngspice/XFOIL run through trace's glibc 2.28 loader (drc's glibc 2.35 aborted one AnalogGym transient) | Drive `trace/scratch/dopt/bundle/dopt_solvers_v1` and `..._v1_glibc` (ledger ok). Install: `slurm/dopt_bundle_install.sh v1 DEST` (branch claude/confident-hodgkin-3ec799) |
| `/project/community/wxu2/dopt/repo/harness` | harness checkout (format v2 marker `dopt/FORMAT_V2`) used by B1 and the measurement | code, on GitHub | re-deploy from the branch |
| `/project/community/wxu2/dopt/envs/ingest` | W1 ingest downloads (`scripts/dopt/fetch_job.sh MAKE_ENV=1`, branch claude/con1-2m-rows-e5f775) | pandas, pyarrow, numpy, unpinned | rebuilt by that script |
| `/project/community/wxu2/envs/hfdl` | venv for weight downloads (`setup_kshot.sh`) | huggingface_hub 1.32.0, hf-xet 1.6.0 | in `envs_buildfiles.tar.zst` |
| `/project/community/wxu2/envs/dsv4` | empty python 3.12.3 venv (pip only) | — | in `envs_buildfiles.tar.zst` |
| `/home/wxu2/venvs/{moss,mosstp,mossdbg,sumo}` | industrial track (traffic); `mosstp` was built inside `eda.sqsh` | python-moss 1.4.0 + patches (branch claude/happy-curran-9b68a0, `slurm/industrial/traffic/`) | `$HOME` is not wiped; `~/rl`, `~/hard` are on Drive (`orchard/home/*`) |
| `/home/wxu2/images/eda.sqsh` | deleted 11-29; copy on trace `/trace/scratch/biosimmlab/wxu2/hard/eda/` (`eda.sqsh.WHERE`) | CUDA 12.8.1, torch 2.7.1, DREAMPlace 6627f33 | — |
| gone in the 11-30 wipe | `rl/envs/{train,vllm,sim}`, `envs/{vllm029,corpus_o,ownrows_o,d27o}` | rebuild scripts: `scripts/rl/orchard_rebuild.sbatch` + `scripts/rl/corpus_env_lock.txt` (branches con1-*), `slurm/industrial/render/orchard_vllm_setup.sh` | not backed up |

### 1.5 Model weights on Orchard

| path | model / revision | size | backup / re-fetch |
|---|---|---|---|
| `/project/community/wxu2/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (`HF_HUB_CACHE=/project/community/wxu2/hf`; blobs under `hf/blobs`) | Qwen/Qwen3.8-27B @ 1d4bf0f2 (32 files, 18 safetensors shards) | 52 GB | **not on Drive.** Re-download as `envs/setup_kshot.sh` does: `HF_HUB_CACHE=$W/hf HF_XET_HIGH_PERFORMANCE=1 $W/envs/hfdl/bin/hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (3 min 20 s on 12-01), then `envs/hfdl/bin/python envs/verify_weights.py Qwen/Qwen3.8-27B <rev> <snapshot>` must print `WEIGHTS_OK` (sha256 of every file against the hub, 0 mismatched on 12-01) |
| `/project/community/wxu2/hf/models--deepseek-ai--DeepSeek-V4-Flash-0731` (snapshot 7872f01b1d1fe23eabc4c98b48bffcef5a386062) | DeepSeek-V4-Flash, used by `dsv4_teach` | 27 GB visible in the model dir (+ blobs) | not on Drive; re-download at that revision |
| `/project/community/wxu2/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a` | Qwen/Qwen3.5-9B @ c2022362, the one-GPU chain check's model (section 1.3) | 19 GB | not on Drive; `hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a` (1 min 48 s on 12-03) |
| LoRA adapters referenced by stages | `dopt_sft/run1/adapter` (30_measure_sft), B1 checkpoints `dopt_b1/run1/ckpt_*` | | owned by the coordinator session; not part of this manifest's backups |

---

## 2. trace (RHEL 8, AMD EPYC, A40 sm_86, apptainer 1.5.5 with unprivileged user namespaces)

| path | what / used by | versions, notes | backup / rebuild |
|---|---|---|---|
| `/trace/scratch/biosimmlab/wxu2/dopt/envs/harness` (link from `~/dopt/envs/harness`) | micromamba env: dopt harness client, comparators, teacher runs (`slurm/dopt_v4_run.sh`, `dopt_pilot.sh`, `dopt_toy_run.sh`; branch claude/confident-hodgkin-3ec799) | python 3.11.18 (conda-forge): numpy, scipy, openai, cma, pymoo, botorch, gpytorch, torch (CPU), scikit-fem 12.0.2, transformers, jinja2. Freeze: `/trace/home/wxu2/dopt/envs/harness.freeze.txt` | not on Drive; recreated by `slurm/dopt_toy_run.sh` (micromamba, `MAMBA_ROOT_PREFIX=/trace/scratch/biosimmlab/wxu2/dopt/mamba`) |
| `/trace/scratch/biosimmlab/wxu2/dopt/envs/dopt` | families' solver python; source of the bundle's `py/` | python 3.11.18, numpy 2.4.6, scipy 1.17.1, scikit-fem 12.0.2, gfortran | its packages are in the bundle (conda-pack) on Drive; no build script |
| `/trace/scratch/biosimmlab/wxu2/dopt/envs/ngspice`, `/trace/home/wxu2/dopt/envs/bin/{xfoil,micromamba}` | ngspice 44.2 (source build, KLU), XFOIL 6.99 (MIT source), micromamba | AnalogGym warns conda's ngspice 41 is wrong for some DC sweeps | binaries are in the bundle on Drive |
| `/trace/scratch/biosimmlab/wxu2/dopt/bundle/dopt_solvers_v1{,_glibc}` | the solver bundle installed on Orchard and drc | see 1.4 | Drive (ledger ok); build `slurm/dopt_bundle_build.sh v1`, `slurm/dopt_bundle_glibc.sh` |
| `/trace/scratch/biosimmlab/wxu2/dopt/hf/Qwen3.8-27B-tok` | tokenizer + config only, rev 1d4bf0f2 (dopt client) | template equals dx38's | `slurm/dopt_teacher_check.sh` re-fetches it |
| `/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/{slic,engibench_py310,agenticbbo}` | benchmark envs (W5; branch claude/serene-feistel-67df37, `dopt/bench/*/install.sh`) | slic: python 3.12.14, ngspice 41, slic-agent 6f26623. engibench: python 3.10.9 (anaconda3/2023.03-1; the python/3.11.2 module lacks `_ctypes`), EngiBench 0a028c0. agenticbbo: uv 0.13.12, CPython 3.11.18 | each `install.sh`; slic is also inside the bundle |
| `/trace/scratch/biosimmlab/wxu2/dopt_bench/images/*.sif`, `dopt_bench/envs/engdesign/engdesign.sif` | pyadjoint (HeatConduction2D), AgenticBBO agent and surrogate, EngDesign (webots R2023b) | pulled/built by digest (`dopt/bench/README.md`) | Drive `trace/scratch/dopt_bench/images`, `.../engdesign.sif` (ledger ok) |
| `/trace/group/biosimmlab/wxu2/envimg/` | dopt_b1 image build area: `out/dopt_b1_20261203_v3/` (sif, sqsh, md5s, def, freezes), `base/vllm-openai_v0.29.0.sif` (the converted base, kept for rebuilds), `stage/` (build inputs) | see 1.2 | Drive `trace/group/envimg/dopt_b1_20261203_v3` |
| `/trace/scratch/biosimmlab/wxu2/hard/...` (`eda/eda.sif`, `thermal/ice.sif`, venvs under `hard/`) | industrial track | eda: CUDA 12.8.1, torch 2.7.1+cu128, DREAMPlace 6627f33 + GPU-less build patch | `slurm/industrial/*` on branch claude/happy-curran-9b68a0 |

---

## 3. drc (single machine, no scheduler: 4x RTX 4000 Ada + RTX PRO 6000 Blackwell on GPU 4; Ubuntu, glibc 2.35)

| path | what / used by | versions, notes | backup / rebuild |
|---|---|---|---|
| `/storage/wenwenw/envs/vllm_drc` | venv (python 3.12.7 from `/opt/anaconda3`): vLLM server **and** trainer python on GPU 4 (`slurm/dopt_v4_base_drc.sh`, `scripts/con1/drc_arm.sh`, kshot1/2 training) | torch 2.13.0, vLLM 0.29.0, transformers 5.17.0, flashinfer 0.6.18, NCCL 2.29.7, no fla, no accelerate. It sits under the `wenwenw` directory; ownership unconfirmed | no build script; its freeze is `envs/freeze_vllm_drc.txt` (202 lines) in the Orchard backup set (`envs_buildfiles.tar.zst`), which is how envs/kshot was built |
| `/storage/wxu/con1/pylib_fla`, `/storage/wxu/con1/pylib` | `PYTHONPATH` overlays for vllm_drc: flash-linear-attention 0.5.2 (pylib_fla), accelerate 1.11.0 and more (pylib) | without fla, Qwen3.5's gated delta rule falls back to the reference kernel (~760 s/step); fla checked against it, cos ≥ 0.9999 | not on Drive |
| `/home/wxu/corpus_env` (link from `/storage/wxu/corpus/env`) | simulator / corpus client python | python 3.12.14 (uv-managed `/home/wxu/.local/bin/python3.12`), numpy 1.26.4, scipy 1.13.1, pandas 2.3.3, engibench 0.2.0 | `ops/drc_pipeline/build_env.sh` (branch datav4-corpus); freeze `scripts/rl/corpus_env_lock.txt` |
| `/storage/wxu/dopt/solvers` | solver bundle v1 (+ glibc overlay) for the drc dopt arms | as 1.4 | Drive (trace bundle) |
| `/home/wxu/.conda/envs/vllm` | alternative vLLM 0.29 / torch 2.13 env | **broken**: `libtorch_cuda.so: undefined symbol: ncclCommResume` (checked 12-03) | do not use |
| `/storage/wenwenw/envs/d27_drc`, `/storage/wxu/cotenv` | old client envs (dx eval, synthetic CoT) | contents not recorded | — |
| `/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (`HF_HOME=/storage/wxu/huggingface`) | the same Qwen3.8-27B revision as Orchard | 52 GB | not on Drive; re-download as 1.5 |

---

## 4. After the 12-14 Orchard wipe: order of restore

1. Envs: `bash ~/envkit/restore_envs.sh` (live layered stack), **or** the image: `rclone copy gdrive:dopt_backup/trace/group/envimg/dopt_b1_20261203_v3 /project/community/wxu2/images --include dopt_b1_20261203_v3.sqsh --include MD5SUMS` and `md5sum -c`.
2. Weights: the `hf download` + `verify_weights.py` lines of 1.5 (needs `envs/hfdl`, restored in step 1 by `envs_buildfiles.tar.zst`).
3. Solver bundle: `rclone copy gdrive:dopt_backup/trace/scratch/dopt/bundle/dopt_solvers_v1 ...` then `slurm/dopt_bundle_install.sh v1 /project/community/wxu2/dopt/solvers` (and the `_glibc` overlay).
4. Harness checkout and B1 run state (`dopt_b1/`, checkpoints, pool) are the coordinator session's to restore; B1 resumes from its checkpoint with veRL `resume_mode=auto`.

# B1 for the 9B line: prepared, not run (2026-12-04)

Scope: method and data only. Do not propose tests, guards, controls, ablations or diagnostic runs.

**Status.** Owner, 12-03: after the 9B SFT the cold-start's effect is evaluated first; whether to run RL, and on how many GPUs, is decided after that evaluation. Nothing here runs, queues or reserves a GPU.

**What is reused unchanged.** The B1 implementation `analysis/dopt_b1/impl` (package `dopt_rl`, veRL 4f8f090a, `scripts/b1_stage.sh`, `build_pool.sh`, `set_ckpt_lr.py`) with tonight's settings in `configs/b1.yaml`:
- fused triton kernels;
- vLLM `gpu_memory_utilization` 0.75;
- the rollout cache, and the checkpoint and trigger written before the weight sync;
- no warm-up;
- the `dopt_gpg` loss and its policy-change metrics;
- GPG first with `trigger_line_per_day` 0;
- 384 rows per optimizer step.

**What changes for the 9B** (`b1_9b.yaml`, composing `b1.yaml`):

| item | 27B B1 | 9B |
|---|---|---|
| model | Qwen3.8-27B | Qwen3.5-9B @ c2022362 (`QWEN38_27B` set to its snapshot) |
| start | fresh LoRA on the base (design_v3: teacher level with the 27B) | the cold-start adapter, continued (design_v2 §0/§6: the teacher is well ahead of the 9B) |
| LoRA r / α | 64 / 128 | 64 / 32 (the adapter's own) |
| lr | 2e-5 at α 128 | 4e-5 at α 32: (α/r)·lr 2e-5, α·lr 1.28e-3, between Tinker's two Qwen3.5-9B RL runs (`lr_lit.md` L10, L11); then `lr_plan.md`'s K rule, bounds 2e-5 to 1.6e-4 |
| rollout TP | 4 | 1 (one engine per GPU) |
| Ulysses SP, tokens per GPU | 4, 32,768 | `DOPT_B1_SP` ≤ min(GPUs, 4), 131,072 / SP |
| max_num_seqs | 128 | 64 per engine |
| sampler | T 0.6 (27B card) | T 1.0, top-p .95, top-k 20, presence penalty 1.5 (9B card; the measurement's sampler). The presence penalty needs `agent_loop_presence.patch` (three lines, inert when unset) |
| GPUs | 4 | `DOPT_B1_NGPUS`, the owner's decision |

**Prefix pool.**
- Sources: the initial states of the 200 train problems, plus the learner's own end states as they come in.
- The 27B base-on-train episodes and the teacher episodes are other policies' histories. They are not prefix sources here, for the same reason design_v3's amendment dropped the teacher episodes.
- `build_pool.sh` aborts when `BASE_RUNS` holds no episodes. For the 9B, `BASE_RUNS` points at the cold-start model's own train episodes if any are collected before RL. Otherwise that abort is lifted for this pool.

**Environment.** These are the manifest's four faults (`ENV_MANIFEST.md`, branch `claude/great-pasteur-b96471`).
- **On Orchard,** the `dopt_b1` v3 image covers all four. The one-GPU chain check already ran this model through the real `b1_stage.sh` and trainer (job 180171).
- **On drc,** checked on 12-03 for the SFT job (`vllm_drc` + `con1/pylib`):
  - no ROCR/HIP variables are set;
  - `import cutlass` works;
  - ninja is on PATH;
  - accelerate is 1.11, which fails with veRL's transformers 5.12. A veRL run on drc would therefore need accelerate ≥ 1.16 in its environment. The SFT does not use veRL.

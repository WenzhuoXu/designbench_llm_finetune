# B1 on Qwen3.5-9B, one RTX PRO 6000 (drc GPU 4): port plan (2026-12-04)

Scope: method and data only. This is a plan: nothing here has been run, queued or installed.

**Sources.** The B1 code is `analysis/dopt_b1/impl` (b1-impl-4) on veRL 4f8f090a. The rest:
- `lr_plan.md` with its three amendments; `supervise/response_u3.md`; `design_v2.md` §6-8; `design_v3_delta.md`;
- `ENV_MANIFEST.md` §1.3 (branch `claude/great-pasteur-b96471`). Its one-GPU chain check, job 180171, ran Qwen3.5-9B through the real `b1_stage.sh` and trainer on one H100;
- `overnight_20261204.md` (27B B1 timings) and `sft9b/RESULTS_seed0.md`;
- the drc facts in the brief.

**What this replaces.** This plan supersedes `RL_9B.md`, `b1_9b.yaml` and `agent_loop_presence.patch` in this folder wherever they differ:

| item | earlier preliminary port | this plan |
|---|---|---|
| start | continue the cold-start adapter (α 32, lr 4e-5) | SFT adapter merged into the base; fresh LoRA r 64 / α 128, lr 2e-5 (§2) |
| presence penalty | one extra key in the single-request generate, set by an env var | two-request generation as in `dopt/llm.py`, penalty set as an agent-loop kwarg (§3) |
| GPUs, SP, token budget | `DOPT_B1_NGPUS`, SP ≤ 4, 131,072 / SP | 1 GPU, SP 1, 131,072 tokens per micro-batch, activation offload (§4) |
| vLLM | util 0.75, max_num_seqs 64 | util 0.80, max_num_seqs 96, `limit_mm_per_prompt` 0 (§1, §5) |
| adapter path | `run1/final` | `run1e1c/final` (sha1 ad58a396bb98) |
| pool | lift the abort if there are no own episodes | `BASE_RUNS` = the SFT-9B train episodes now being generated; the abort stays (§6) |
| environment | Orchard image / drc accelerate note | a separate veRL venv on drc (§8) |

## 0. What carries over unchanged

The following carry over from B1 as it runs on Orchard on 12-04:
- veRL V1 sync trainer, hybrid engine (rollout and training colocated), `dopt_gpg` loss in bypass mode, no KL;
- `trigger_line_per_day 0` (GPG first);
- the rollout cache, and the checkpoint and trigger written before the weight sync;
- `save_freq 1`, two checkpoints kept, LoRA-only saves, fp32 LoRA master weights;
- `progress.jsonl` with `progress_rule.py --window 24` (the stop rule) and `STOP_REQUEST`;
- the prefix sampler (family round robin, UCB over strata, retirements, learner prefixes);
- the harness workers under the solver bundle's python;
- `k_calls 2`, `answer_cap 1024`, n = 4 siblings, 128 prefixes per update, 384 rows per optimizer step, shuffled mini-batches;
- `enforce_eager: false` (CUDA graphs on) and prefix caching on.

**Batch arithmetic is unchanged.** The 27B layout (SP 4 on 4 GPUs) already has data-parallel degree 1, the same as one GPU. Batch balancing, padding to mini-batches and the loss normaliser (`global_batch_size` = 384) are therefore identical.

**Which impl copy.** The copy deployed to drc is the Orchard version current at port time, in its own directory. It may carry the learner-prefix FIFO cap and the progress dedupe planned in `response_u3.md`; neither is in the local copy read for this plan.

## 1. Colocated rollout and training on one GPU (sleep mode)

**Settings.** `hybrid_engine: true`, `enable_sleep_mode: true`, `free_cache_engine: true`, `param_offload: true`, `optimizer_offload: true`, `model.lora.merge: true`. With a merged sync, vLLM sleeps at level 2 (design_v2 §7, `vllm_async_server.py:1441-1457`): weights and KV are discarded, and the sync re-sends merged bf16 weights at every wake-up. The trainer's fp32 parameters and Adam state go to host RAM while vLLM runs.

Memory per phase. The card has 95.6 GiB usable (97,887 MiB).

| phase | on the GPU | basis |
|---|---|---|
| rollout | vLLM at `gpu_memory_utilization` **0.80** = 76.5 GiB: bf16 weights ~18 GB; graphs and workspace ~3 GB (estimate); KV + GDN cache ~56 GiB ≈ **1.8 M tokens**. Plus ~12 GB the trainer process keeps while offloaded. Total ≈ 89 GiB | KV scaled from the measured 2,090,983 tokens at 0.90. The ~12 GB is from the H100 chain check: wake-up peak 72.4 GB at 0.75 × 80 GB = 60 GB |
| training | fp32 base 35.7 GB; LoRA parameters + gradients + Adam, fp32, ~2.8 GB (173.1 M × 16 B); activations of one 131,072-token micro-batch with activation offload ~15-25 GB (estimate); sleeping vLLM ~3.5 GB. Total ≈ 57-67 GB | 35.7 GB measured in the chain check; 3.5 GB measured on the 27B run (`overnight_20261204.md` 04:35) |
| weight sync + wake | trainer parameters for the merge, 6 GB buckets, vLLM weights rebuilt, then KV re-allocated | the chain check's three wake-ups fit 80 GB at 0.75 |

**Why 0.80.** 0.85 leaves under 2 GiB above the ~12 GB trainer residue: the wake-up out-of-memory failure that moved the 27B from 0.90 to 0.75. 0.80 keeps ~6.5 GiB free.

## 2. Start policy and LoRA

**What the B1 code supports.**
- **`lora_adapter_path: null`** gives a fresh PEFT LoRA from the yaml's r / α / `target_modules`. This is v3's path, running live on the 27B. It also ran on this 9B in chain check 180171: 496 LoRA keys, i.e. the same 248 text-tower modules as the SFT adapter.
- **`lora_adapter_path: <PEFT dir>`** loads `PeftModel.from_pretrained(..., is_trainable=True)` with the adapter's own config (design_v2 §6). It has never run in a B1 job.
  - The SFT adapter's `target_modules` is a regex on `model.language_model.layers.*` (`cfg_sft9b.yaml`). Whether it maps onto the module tree veRL instantiates is **not verified**; a mismatch would load nothing and leave the base policy.
- Pair mode's reference is veRL's stock adapter-off pass. `ref_adapter.py` (a frozen SFT reference) is unused since v3.

**Choice: merge `run1e1c/final` into the base offline, then train a fresh LoRA** with r 64, α 128, the same 12 module names, B = 0, and `model.lora.merge: true`. Reasons:
1. It is the exact code path that runs live (27B) and ran on this model (180171). The adapter-load path has an unverified key-mapping risk.
2. The lr rule in force (`lr_plan.md` amendment 3) and its readings were set at α 128 with LoRA B starting at 0. The rule therefore applies without re-derivation (§4).
3. The adapter-off reference becomes the SFT policy, which is the start policy, so the code's pair path stays correct if it is ever used. It is unreachable at trigger line 0.
4. The SFT and RL deltas do not share one rank-64 budget.

**Cost.** One CPU job on drc (~36 GB RAM for an fp32 merge) and ~19 GB of disk.

**How the merge is done.**
- Load the snapshot in fp32 with the class the SFT trainer used (`Qwen3_5ForConditionalGeneration`; adapter keys `model.language_model.layers.*`), then apply the adapter.
- `merge_and_unload()`. Check that 248 modules merged, cast once to bf16, and save safetensors.
- Copy every non-weight file of snapshot c2022362 unchanged: `config.json`, the tokenizer files, the chat template, `generation_config.json`, the preprocessor / processor configs. The harness render, the pool tokenizer, veRL's processor (M-RoPE position ids) and `_generation_defaults` all read these, so renders and EOS ids stay those of measurement.
- Write `MERGE.json` with the adapter sha1, the base revision and the per-shard sha1s.

**vLLM side.**
- The merged sync runs vLLM without LoRA. No `max_lora_rank` is needed during RL. This path was fixed by veRL PR #7014 for Qwen3.5 r 64 (b1.yaml comment). In the chain check, sync plus wake-up took 55-58 s per update on an H100.
- The alternative (`merge: false`, vLLM `enable_lora`, `max_lora_rank 64`, adapter-only sync at sleep level 1) is **not verified** at the pin for Qwen3.5's GDN projections. It would also add LoRA compute to every decode step.
- The measured 943 tok/s rate (§5) was LoRA-served. Merged serving should be at least as fast; this is **not measured** and not counted below.
- The final heldout measurement serves the merged dir as base with the RL adapter as a LoRA module: `--enable-lora --max-lora-rank 64`, as the SFT measurement did.

**Rounding.** The merged bf16 start differs from the measured LoRA-served SFT policy only by bf16 rounding of W + ΔW. The trainer reads the same bf16 values (upcast), so rollout and trainer agree at update 0.

## 3. Think budget and response length

**Think budget: keep 8,000.**
- The 9B SFT model thinks 1,918 / 1,573 / 2,790 / 2,418 tokens per decision (T1-T4), and the budget binds on 0.8 / 0.5 / 7.2 / 3.9% of decisions. Lowering it would save little and would change the policy that was measured.
- The budget comes from each prefix's episode header (`ep.think_budget`). The pool admits only episodes run at 8,000, and the trainpool ran at `--think-budget 8000`.

**Length settings: unchanged.**
- `answer_cap` 1,024.
- `data.max_response_length` 9,216 ≥ 8,000 + close ids + 1,024. `max_prompt_length` 121,856 has no runtime effect.
- vLLM `max_model_len` 131,072 = `dopt.context.MAX_MODEL_LEN`.

**Sampler: the 9B measurement sampler.** T 1.0, top-p 0.95, top-k 20, presence penalty 1.5, min_p 0, `repetition_penalty` from the snapshot's `generation_config.json`. This keeps design_v2 §6's rule that the training sampler equals measurement's.

**Generation becomes two requests, as `dopt/llm.py` (this branch) does.**
1. Think: `max_tokens` 8,000, stopping at `</think>` and the EOS ids.
2. Answer: from P + think + close, `max_tokens` 1,024, stopping at `<|im_end|>` and EOS.

**Why two requests.** vLLM's presence penalty counts only the request's own output tokens. In measurement the answer request is therefore not penalised for thinking tokens. B1's single request (`_decide`: one generate of budget + cap) would penalise answer tokens for repeating thinking tokens, a different answer distribution. With penalty 0, the 27B, the two forms are equivalent, so the change is gated on `presence_penalty > 0` and leaves the 27B code path as it is.

**Side effect.** The answer overrun past the cap (REVIEW_LOG item 10) disappears.

**Masks.** A sampled `</think>` keeps mask 1. The forced-close ids keep mask 0.
- Whether veRL's `generate` returns the stop token in `token_ids` is **not verified**. If it does not, append the `</think>` id with mask 1 and log-prob 0; the rollout log-prob feeds only metrics under bypass mode.

**Sampler vs trainer.** The trainer scores tokens under the plain softmax, so the penalty adds to the existing top-k/top-p sampler-trainer difference, which `gpg` treats as a surrogate (design_v2 §6).
- vLLM's processed log-probs include the penalty, so the clip-fraction floor (`clipfrac_mb0`) will sit above the 27B's 0.75-0.79%. The lr rule reads mb2 − mb0, so the floor cancels.

## 4. Trainer: token budget, micro-batches, SP, checkpointing, lr

| setting | 27B B1 (4 H100) | 9B port (1 RTX PRO 6000) | why |
|---|---|---|---|
| Ulysses SP | 4 | **1** | SP splits a sequence across GPUs |
| `ppo_max_token_len_per_gpu`, `log_prob_max_token_len_per_gpu` | 32,768 (× SP 4 = 131,072) | **131,072** | `rearrange_micro_batches` asserts budget ≥ longest row. Rows reach ~131k (T3 prompts > 65k exist: 63 SFT rows dropped). Dynamic batching packs every micro-batch to near the budget |
| activation memory at that budget | (32k per GPU) | **`model.enable_activation_offload: true`** | Chain check: 52.4 GB peak at ≤ 32,768 tokens, i.e. ~14 GB of activations per 32k on top of 38.5 GB static. At 131k that is ~56 GB, ~95 GB in total: over the card |
| activation offload support | — | **not verified** at 4f8f090a's V1 engine | If the key is not honoured, `fsdp_config.offload_policy: true` (FSDP2 CPU offload, weights streamed per layer) frees the 36 GB instead; also **not verified** |
| gradient checkpointing, fused kernels (triton), remove padding | on | on (unchanged) | triton on sm_120 **not verified**; fla 0.5.2 already runs there (SFT) |
| `model_dtype`, offload | fp32, param + optimizer offload | unchanged | fp32 LoRA master: bf16 would round away 2e-5 steps |
| rows per optimizer step | 96 × 4 = 384, ~3 steps per update, shuffle | unchanged | same gradient noise per step as the run the lr rule was set on |
| LoRA r / α, lr | 64 / 128, 2e-5 constant, no warm-up | **64 / 128, 2e-5** (fresh) | α·lr = 2.56e-3, inside the two Tinker Qwen3.5-9B LoRA RL runs (6.4e-4 and 2.6e-3, `lr_lit.md` L10-L11) |
| lr rule | `lr_plan.md` amendment 3 | unchanged | see the reading rules below |

**Reading rules on the 9B's own numbers.**
- D = `clipfrac_mb2 − clipfrac_mb0`: above 1.5%, lr ÷ 1.5; below 0.05% on two consecutive updates from update 4, lr × 1.5 (upper bound 4e-5). At most one change per two updates.
- Rollback rule 4 reads against the 9B run's own update 1, its only start-policy rollout. The 27B's base level of .047-.057 does not apply. The invalid share and response length also compare to the 9B's update 1. `progress_fixed` needs two consecutive readings more than .01 below that level.
- Changes on resume go through `set_ckpt_lr.py`, which globs `optim_world_size_1_rank_0.pt`; there is one rank.

## 5. Group size, prompts per update, concurrency, time per update

**Group and update size: unchanged from B1.**
- n = 4 siblings per prefix; 128 prefixes per update (32 per family by round robin): 512 sessions per update.
- ~1,024 rows per update. The 27B run had 1,013-1,030, i.e. 1.98-2.01 rows per session at k = 2.
- 384 rows per optimizer step.
- **Why not smaller:** the stop rule (windows of 24 updates), the lr rule and the sampler's per-update statistics are defined on this update size. A smaller update would change the method, not the infrastructure.

**Concurrency.**
- All 512 sessions are submitted at once.
- vLLM `max_num_seqs` **96**. KV at 0.80 is ~1.8 M tokens at ~23k KV tokens per running sequence (measured), i.e. ~77 sequences without prefix sharing. The 4 siblings share the branch prompt, and vLLM queues the rest.
- `max_num_batched_tokens` stays 16,384.
- `limit_mm_per_prompt` {image 0, video 0}, as the drc measurement server; the 2,090,983-token KV figure was measured with it. Whether veRL forwards it through `engine_kwargs.vllm` is **not verified**.
- Harness: `agent.num_workers` 8 × `DOPT_AGENT_THREADS` 2 = 16 single-threaded harness processes on the 24-thread Xeon. The stage formula (CPUs − 16)/16 would give 1 per worker. Free CPUs on drc at run time are **not verified**.

**Time per update.**

| part | arithmetic | time |
|---|---|---|
| tokens generated | 1,024 decisions × (2,175 thinking: the T1-T4 mean, equal family weights + ~400 answer, **assumed**, not measured for the 9B) ≈ 2.66 M | |
| rollout, measured rate | 2.66 M / 943 tok/s (40 sequences, the same two-request client with prefix caching, so its extra prefill is included) | 47 min |
| rollout, extrapolated | step time from the two measured points (~22 tok/s at 40, ~26 at ~22): 30 ms + 0.39 ms × running → 60 ms at 77 running ≈ 1,280 tok/s → 2.66 M / 1,280 | 35 min |
| rollout tail | last sessions: up to 3 decisions × ~100 s at ~26 tok/s | +5 min |
| training tokens | 0.87 × 1,024 ≈ 890 trained rows (27B: 861-933) × 23.7k (prompt 21.1k = 25.5M tokens / 893 rows − 7.5k response on the 27B run, + 2.6k response) ≈ 21.1 M | |
| training | 21.1 M / 2,233 tok/s (9B LoRA SFT on this GPU, same forward + backward over prompt + response; veRL's rate here is **not measured**) | 2.6 h |
| checkpoint + weight sync | 39-46 s + 55-58 s (H100 chain check, this model) | ~2 min |
| **per update** | | **≈ 3.3-3.5 h** |

Later data point (12-04 09:33, trainpool run on this GPU, same model, client and settings, first 7 min, so early
decisions with shorter prompts): 1,829 generated tok/s mean at 71 running sequences, KV 36% (max 45%), up to 8 waiting.
At that rate the rollout of 2.66 M tokens is ~24 min; the training part dominates the update either way.

**What follows from this.**
- About 7 updates (21 optimizer steps) per day.
- The stop rule cannot fire before 3 × 24 = 72 updates, about 10-11 days.
- The first start adds ~7 min (launch to first rollout, chain check).

## 6. Prefix pool (pool_v1 for the 9B)

**Where it is built.** On trace, as for the 27B. That is the proven env: `$S/envs/harness` has torch, which `pool.py` imports at module level, and the bundle-pinned transformers 5.25.1 / tokenizers 0.23.3 / jinja2 3.1.6. It also has 64 CPUs for the replay re-solve.

**`build_pool.sh` needs no edit.** Every input is an environment variable.

| variable | 27B pool_v1 | 9B pool |
|---|---|---|
| `TOK` | `$S/hf/Qwen3.8-27B-tok` | `$S/hf/Qwen3.5-9B-tok` (tokenizer + config files of snapshot c2022362, the same files as the merged dir) |
| `BASE_RUNS` | `$S/runs/v4_train_base/episodes` | `$S/runs/v4_train_sft9b/episodes` (run root holding `cs1_qwen35_9b/<pid>__s0.jsonl`, copied from `gdrive:dopt_backup/drc/home/dopt_9b/trainpool/runs/sft/episodes`, which `dopt9b_trainpool.sh` writes) |
| `H` | trace harness checkout | a checkout at the commit of drc `/home/wxu/dopt_9b/repo_meas`, the harness the episodes were generated with, so replay renders and hashes match |
| `V4`, `FAMS` | v4 train, T1-T4 | the same; the four files' sha256 must equal those logged in the trainpool `LOG.txt` |
| `OUT`, `DREL` | `$S/b1/pool_v1`, `trace/scratch/dopt/b1/pool_v1` | `$S/b1/pool_v1_9b`, `trace/scratch/dopt/b1/pool_v1_9b` |
| `TEACHER_SOURCES` | unset (0) | unset (0): no teacher prefixes (design_v3 amendment) |
| `DOPT_POOL_ALLOW_UNFINISHED` | — | unset if all 200 episodes finished; 1 only to build from running episodes' snapshots |

Fixed flags: `--k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3`, max-model-len from the harness (131,072).

**What it produces.**
- `pool.jsonl` (written last):
  - one `initial` entry per train problem (200);
  - SFT-9B prefixes `upto` = 1 … t_cut per replay-verified episode, excluding done episodes, remaining < 2, and prompts that cannot fit 131,072 with 8,000 + close + 1,024. That is roughly 200 × ~38 ≈ 7,600 entries (estimate).
- `episodes/*.jsonl` (compact logs, paths relative to the pool dir), `family_units.json`, `pool_report.json` (counts by stratum and source, median prompt length, settings), `pool.sha1`.
- The SFT-9B episodes have actor kind `llm`, so `pool.py` labels them `base`. `progress.jsonl`'s fixed set (initial + base) is therefore the start policy's own states; no code change.
- Relay: Drive (`gbk.sh keep`), then drc `/home/wxu/dopt_9b/rl/pool_v1_9b`, checked against `pool.sha1`.

## 7. Multi-GPU, Orchard and 27B assumptions, and their 1-GPU replacements

| where | assumption | replacement |
|---|---|---|
| `b1.yaml` | `n_gpus_per_node 4`, rollout TP 4, SP 4, 32,768 tokens per GPU | 1, 1, 1, 131,072 (§4) |
| `b1.yaml` | `model.path` = Qwen3.8-27B via `QWEN38_27B` | the variable name is kept and set to the merged 9B dir |
| `b1.yaml` | T 0.6 (27B measurement sampler) | T 1.0 / top-p .95 / top-k 20, presence 1.5 (agent loop) |
| `b1.yaml` | util 0.75, max_num_seqs 128, `agent.num_workers` 16 | 0.80, 96, 8 |
| `b1.yaml` | `compilation_config.pass_config` TP>1 fix | kept; inert at TP 1 |
| `b1.yaml` | Ray env vars | add `VLLM_USE_FLASHINFER_SAMPLER: "0"`, as every drc vLLM job sets it |
| `agent_loop.py` | single request (valid only without penalties) | two requests when `presence_penalty > 0` (§3) |
| `agent_loop.py` | EOS fallback ids of the 27B snapshot | read from the merged dir's `generation_config.json` (copied from c2022362); the fallback is unused |
| `harness_worker.py`, chat template | tokenizer = `model.path` | unchanged: the merged dir carries c2022362's tokenizer and template, so renders equal measurement's (`--tokenizer` = the snapshot) |
| `b1_stage.sh` | `W=/project/community/wxu2` paths, Drive pool-fetch loop, `envs/kshot` ninja, `CUDA_HOME=/usr/local/cuda-13.0`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, CPUs from Slurm, `/tmp` Ray dir, chain `USR1` stop | drc paths (§9); local pool + sha1 check; `$VENV/bin` ninja; drc's CUDA toolkit (path **not verified**); `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4`; `DOPT_B1_CPUS=24`, `DOPT_AGENT_THREADS=2`; Ray `_temp_dir` and caches under `/home/wxu/dopt_9b` (drc `/` was 98% full on 12-03); `flock $W/gpu4.lock` as the other GPU-4 jobs; `USR1` inert (no time limit on drc) |
| `build_pool.sh` | 27B tokenizer, base-27B episodes | env overrides (§6) |
| `install_deps.sh` | Orchard `envs/verl` | replaced by the drc venv (§8) |
| `trainer.py`, `pool.py`, `adv.py`, `reward.py`, `losses.py`, `pairs.py`, `progress_rule.py`, `set_ckpt_lr.py` | none that depend on GPU count (dp = 1 in both layouts) | unchanged |

## 8. drc environment: what must be installed or confirmed

**A separate venv, `/home/wxu/dopt_9b/envs/verl9b`.** `vllm_drc` stays as the measurement env. Whether veRL 4f8f090a runs in `vllm_drc` is **not known**, and its transformers 5.17.0 is outside veRL's `<5.13`.

- **Base.** The dopt_b1 image's 247 exact pins (`/opt/dopt/pins.txt`, ENV_MANIFEST §1.2), installed `--no-deps`:
  - torch 2.13.0+cu130, vLLM 0.29.0, transformers 5.12.1, accelerate 1.16.0 (1.11 fails with 5.12: manifest fault 2);
  - tensordict 0.10.0, TransferQueue 0.1.11, flashinfer 0.6.18, fla 0.5.2, nvidia-cutlass-dsl 4.6.2;
  - veRL from `repo_verl` at 4f8f090a, `--no-deps`.
- **Rebuilt for sm_120.** The image's builds are sm_90 only.
  - causal-conv1d 1.7.0: the drc build, reused.
  - flash-attn 2.8.3: veRL's remove-padding path packs rows and needs varlen flash attention. An sm_120 build is **not verified**.
- **Confirmed present in the venv:**
  - vLLM 0.29's sm_120 kernels, the ones `vllm_drc` uses for measurement;
  - ninja on PATH;
  - `import cutlass` (works in `vllm_drc` per RL_9B.md);
  - PEFT version (fresh-LoRA path only);
  - triton for the fused log-prob kernel on sm_120.
- **Host RAM: not verified.** The actor process used 98-107 GB in the chain check. Activation offload adds up to ~34 GB pinned at 131k-token micro-batches (estimate). The 16 harness workers and Ray come on top.
- **Disk: not verified.** Free space under `/home/wxu/dopt_9b` is needed for the env (~15 GB), the merged model (~19 GB), 2 checkpoints × ~2.1 GB, the rollout cache (~1 GB) and the rollout logs. `/storage` was full on 12-03.

## 9. Files and launch shape

**Create** (in `analysis/small_base_scout/rl9b/`, then copied to drc):
- [ ] `configs/b1_9b.yaml`: `defaults: [b1, _self_]` with the overrides below.
- [ ] `configs/agent_loops_9b.yaml`: the `dopt_b1` entry with `k_calls 2`, `answer_cap 1024`, `presence_penalty 1.5` and `log_dir`.
- [ ] `agent_loop_two_request.patch` against `dopt_rl/agent_loop.py`. It adds:
  - a `presence_penalty` init kwarg (default 0.0);
  - two-request `_decide` when it is > 0;
  - the penalty sent on both requests and recorded in the episode header's `sampling`;
  - `think_mode` `forced_close_kshot3` in that case.
- [ ] `scripts/b1_stage_9b.sh`: drc copy of `b1_stage.sh` with the §7 replacements, launching `--config-name=b1_9b`.
- [ ] `scripts/merge_sft_adapter.py`: §2 merge, writes `/home/wxu/dopt_9b/merged_run1e1c/` + `MERGE.json`.
- [ ] `scripts/build_verl9b_env.sh`: §8 venv.
- [ ] On trace: `$S/hf/Qwen3.5-9B-tok`, `$S/runs/v4_train_sft9b/episodes/`, the harness checkout at the `repo_meas` commit; then `build_pool.sh` with the §6 env overrides.
- [ ] On drc: `/home/wxu/dopt_9b/rl/impl` (Orchard impl + patch + the two configs; Python files installed by temp name + `mv`, never edited under a running job), `/home/wxu/dopt_9b/rl/pool_v1_9b`.

**Unchanged:** `configs/b1.yaml` (composed, not edited) and the files in the last row of §7.

**`b1_9b.yaml` overrides:**
```yaml
defaults: [b1, _self_]
actor_rollout_ref:
  model: {path: "${oc.env:QWEN38_27B}", lora_rank: 64, lora_alpha: 128, lora_adapter_path: null,
          enable_activation_offload: true}
  actor:
    ppo_max_token_len_per_gpu: 131072
    fsdp_config: {ulysses_sequence_parallel_size: 1}
    optim: {lr: 2.0e-5}
  rollout:
    tensor_model_parallel_size: 1
    gpu_memory_utilization: 0.80
    max_num_seqs: 96
    temperature: 1.0
    log_prob_max_token_len_per_gpu: 131072
    engine_kwargs: {vllm: {limit_mm_per_prompt: {image: 0, video: 0}}}
    agent: {num_workers: 8, agent_loop_config_path: "${oc.env:DOPT_B1_CONFIGS}/agent_loops_9b.yaml"}
trainer: {n_gpus_per_node: 1}
ray_kwargs: {ray_init: {runtime_env: {env_vars: {VLLM_USE_FLASHINFER_SAMPLER: "0"}}}}
```
Keys absent from the pinned yaml tree (`enable_activation_offload`, `limit_mm_per_prompt`) take a leading `+` on the command line if Hydra refuses them from the primary config. This is **not verified**, as README TODO 7.

**Order of inputs:**
1. trainpool episodes (running);
2. pool on trace → Drive → drc;
3. merge (drc CPU);
4. venv;
5. impl copy;
6. launch.

**Launch shape (not to be run now):**
```bash
# drc, GPU 4 (the stage takes /home/wxu/dopt_9b/gpu4.lock); resume = the same command (resume_mode auto + rollout cache)
DOPT_B1_IMPL=/home/wxu/dopt_9b/rl/impl DOPT_B1_RUN=/home/wxu/dopt_9b/rl/run1 \
DOPT_B1_POOL=/home/wxu/dopt_9b/rl/pool_v1_9b QWEN38_27B=/home/wxu/dopt_9b/merged_run1e1c \
DOPT_HARNESS=/home/wxu/dopt_9b/repo_meas DOPT_SOLVER_BUNDLE=/storage/wxu/dopt/solvers \
VENV=/home/wxu/dopt_9b/envs/verl9b \
bash /home/wxu/dopt_9b/rl/impl/scripts/b1_stage_9b.sh
#   -> $VENV/bin/python -m dopt_rl.trainer --config-path=$DOPT_B1_IMPL/configs --config-name=b1_9b
#   stops on progress_rule.py (window 24) or $DOPT_B1_RUN/STOP_REQUEST; then the one heldout measurement
```

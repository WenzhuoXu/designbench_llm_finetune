# Small base model for the cold start → RL pipeline (scout, 2026-12-03)

Scope: method and data only. Do not propose tests, guards, controls, ablations or diagnostic runs.

**Question (owner, 12-03).** Qwen3.8-27B with thinking is level with the DeepSeek-V4.1-Flash teacher (T2: +.029, se .034), so cold-start SFT on Flash episodes cannot lift it. Is there a newest-generation 7–10B open model that the Flash teacher clearly beats, so that Flash episodes → cold-start SFT → B1 RL works, while the base stays capable on simulators never trained on?

## 1. Shortlist: newest 7–10B open thinking models, ranked on cited benchmarks

**Rule** (coordinator addenda 1 and 2):
- latest release of its family as of 2026-12-03, with no newer same-size successor;
- 7–10B total parameters, native thinking mode;
- context ≥ 64k (T3 prompts reach 93k tokens under these tokenizers; 128k+ preferred);
- architecture in vLLM 0.29.0;
- licence allows fine-tuning and publishing.

Every fact is from the model's Hugging Face card, its `config.json` / `tokenizer.json` / chat template, or vLLM's registry at tag v0.29.0. Release date = HF `createdAt`. Benchmark numbers are each card's own, so harnesses and settings differ across rows (indicative only). The rank orders the survivors on the benchmarks closest to this task (science reasoning: GPQA-Diamond; multi-turn tool use: BFCL / τ² / Terminal-Bench / SWE-bench Verified).

| rank | model (HF id) | release | params (total) | GPQA-D | math | LiveCodeBench | agentic / tool use | context | licence | measured here |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 2026-02-27 | 9.65B (9B LM + ViT + MTP) | **81.7** | HMMT-Feb25 83.2 | v6 65.6 | **BFCL-V4 66.1, τ²-Bench 79.1**; Terminal-Bench 2.1 27.0, SWE-V 60.0 (as measured on the MiMo card) | 262k (1.01M YaRN) | Apache-2.0 | yes |
| 2 | [XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B) (SFT of Qwen3.5-9B) | 2026-09-21 | 9.41B | n/r | n/r | n/r | **Terminal-Bench 2.1 37.1, SWE-V 61.1, Toolathlon 35.2** (vs 27.0 / 60.0 / 25.9 for Qwen3.5-9B on the same card) | 262k | MIT | yes |
| 3 | [ibm-granite/granite-4.2-8b](https://huggingface.co/ibm-granite/granite-4.2-8b) | 2026-08-07 | 8.79B | 64.1 | AIME25 86.7 | v6 73.2 | BFCL-V4 52.4, τ³ 58.1, Terminal-Bench 2.1 20.6, SWE-V 47.7 | 128k | Apache-2.0 | no |
| 4 | [mistralai/Ministral-3-8B-Reasoning-2512](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512) | 2025-12 | 8.92B | 66.8 | AIME25 78.7 | 61.6 | n/r | 256k | Apache-2.0 | no |
| 5 | [nvidia/NVIDIA-Nemotron-Nano-9B-v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2) | 2025-08-18 | 8.89B | 64.0 | AIME25 72.1 | 71.1 | BFCL v3 66.9 | 128k | NVIDIA Open Model | no |
| 6 | [tiiuae/Falcon-H1R-7B](https://huggingface.co/tiiuae/Falcon-H1R-7B) | 2026-01-05 | 7.59B | 61.3 | AIME25 83.1 | v5–v6 68.6 | Terminal-Bench Hard 4.9 | 262k | Falcon-LLM | no |
| 7 | [deepseek-ai/DeepSeek-R1-0528-Qwen3-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B) | 2025-05-29 | 8.19B | 61.1 | AIME25 76.3 | 60.5 | n/r | 128k | MIT | no |
| 8 | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | 2026-03-02 | 8.0B (4.5B effective) | 58.6 | AIME2026 42.5 | v6 52.0 | τ² 42.2 | 128k | Apache-2.0 | no |

**Why these two are measured.**
- Qwen3.5-9B leads every science-reasoning and tool-use row that reports it (GPQA-D 81.7 against ≤ 66.8 for the rest; BFCL-V4 66.1 against 52.4; τ²-Bench 79.1 against ≤ 55.1). It is the newest Qwen at 7–10B: no Qwen3.6/3.7/3.8 small size exists (Qwen3.6 is 27B and 35B-A3B; Qwen3.8 is 27B, Flash-Next and 2.4T-A95B).
- MiMo-V2.6-Distill-Qwen-9B is the newest model in the survey (Sept 2026). It beats its own Qwen3.5-9B base on all three agentic rows of the same card, which is the only same-harness comparison between two candidates.
- Granite-4.2-8B leads AIME25 and LiveCodeBench, but trails both on GPQA-D, BFCL-V4, Terminal-Bench and SWE-V.

**Checked and out:**
- **Inkling-2-Mini** ([card](https://www.thinkingmachines.ai/model-card/inkling-2-mini/)): 26.4B total (3.4B active, 3 loops). Its `Inkling2LoopForConditionalGeneration` class exists only on vLLM main, not in v0.29.0.
- **GLM:** GLM-4.6V-Flash (10.3B, MIT) reports no text benchmarks. GLM-4.7-Flash is 31B.
- **MiniMax, DeepSeek (native), Llama:** no 7–10B release (MiniMax M3.1-Flash 220B, H3 33B; DeepSeek V4.1-Flash 763B; nothing after Llama 4).
- **Superseded:** Qwen3-8B (→ Qwen3.5-9B); GLM-Z1-9B and GLM-4.1V-9B-Thinking (→ GLM-4.6V-Flash); Llama-3.1-Nemotron-Nano-8B (→ Nemotron Nano 9B v2); MiMo-7B-RL (→ the V2.6 distill); Granite 4.1 (→ 4.2).
- **64k context only:** Intern-S1-mini, Step3-VL-10B, Olmo-3-7B-Think, Nemotron-3.5-Bolt-E4B.
- **Failing a hard requirement:**
  - SenseNova-Loop-9B: not in any vLLM release.
  - Apertus-v1.5-8B: fork-only vLLM, gated access.
  - TwIL-8B: non-commercial licence.
  - Hunyuan-7B: licence excludes the EU, UK and South Korea.
- **Just above range:** Gemma-4-12B (11.96B).

## 2. Measured: teacher margin on the training families (paired Flash − candidate)

**Setup.** The same harness and settings as the Qwen3.8-27B base arm:
- format v2, B = 40, k_recent 3, seed 0;
- thinking force-closed at 8,000 tokens, answer cap 1,024, serving length 131,072;
- template-default thinking, render kwargs `{preserve_thinking: False}`;
- sampling from each model card or `generation_config.json`:
  - Qwen3.5-9B: T 1.0, top-p 0.95, top-k 20, presence penalty 1.5;
  - MiMo: T 0.6, top-p 0.95, top-k 20.

**Problems:** the 12 T2 train problems of `teacher_select`, plus 3 train problems each of T1, T3 and T4 (the `teacher_gpt/batch1` set). Flash episodes exist for all 21.

**Where it ran.** On trace, one A40 per arm, vLLM 0.29.0+cu129:
- Qwen3.5-9B: job 776713, 41 episodes in 3 h 47 min, 0 failed.
- Episodes: `/trace/scratch/biosimmlab/wxu2/dopt/scout/runs/<slug>/episodes`, backed up to Drive at `trace/scratch/dopt/scout/runs/<slug>`.
- Tables: `code/table_train_q35.{md,json}`, built by `code/scout_table.py`.

**Metrics.**
- Paired = Flash − candidate on the same problem: mean (se, wins/ties/losses for Flash).
- S_B / S_20 are the primary metric where the witnesses are not saturated (T1, T2).
- For T3 (mass) and T4 (added cost) the final raw objective is the primary metric. It is shown as log(objective ratio), with > 0 meaning the candidate's design is worse, on problems where both end feasible.

### 2.1 Flash − Qwen3.5-9B (with Flash − Qwen3.8-27B on the same problems)

| family (n) | ΔS_B vs 9B | ΔS_20 vs 9B | objective, 9B vs Flash | ΔS_B vs 27B | ΔS_20 vs 27B |
|---|---|---|---|---|---|
| T2 (12) | **+.216** (.037, 12/0/0) | **+.127** (.041, 11/0/1) | L/D lower on 11/11 both-feasible; mean log ratio +.245 (.038) | +.029 (.034, 9/0/3) | −.043 (.035, 6/0/6) |
| T3 (3) | **+.456** (.040, 3/0/0) | **+.447** (.065, 3/0/0) | mass +34% (log +.291, se .067, 3/0/0) | +.059 (.030) | +.150 (.078) |
| T4 (3) | +.120 (.091, 3/0/0) | +.139 (.096, 3/0/0) | cost 1.4–33.8 USD vs Flash 0.016–0.16 (log +4.41, se 1.61, 3/0/0) | −.009 (.034, n 2) | −.018 (.068, n 2) |
| T1 (3) | +.007 (.016, 1/1/1) | +.014 (.033) | power ×2.1 on the 2 both-feasible (log +.742, se .303) | +.005 (.006) | +.009 (.013) |

- **On T2, Flash beats the 9B on all 12 problems.** S_B is .754 for Flash and .538 for the 9B; the 9B ends infeasible on `T2_naca_0040`.
- **On T3 and T4, Flash's designs are better on every problem.** The 9B's T3 S_B (.462) sits barely above the feasibility level of .5. On T4 its final costs are 14–2,100× Flash's.
- **On T1 the S scores tie** (three headroom/repair problems, S saturated; both fail `T1_ldo_folded_cascode_0086`), but the 9B's designs use about twice the power.
- **The 27B is level with Flash on every family.**

### 2.2 Behaviour per family

| arm | family | S_20 | S_B | feasible_B | format errors / decision | refused / decision | thinking tokens / decision | forced close |
|---|---|---|---|---|---|---|---|---|
| Flash | T1 / T2 / T3 / T4 | .649 / .612 / .860 / .932 | .658 / .754 / .918 / .966 | .67 / 1 / 1 / 1 | 0 / 0 / 0 / 0 | .008 / .004 / 0 / .033 | 7,028 / 2,414 / 3,529 / 1,779 | (redraws) |
| Qwen3.8-27B | T1 / T2 / T3 / T4 | .640 / .655 / .710 / .954 | .653 / .725 / .859 / .977 | .67 / 1 / 1 / 1 | .022 / 0 / .111 / .025 | .007 / 0 / .016 / .087 | 7,096 / 6,300 / 7,081 / 7,349 | .75 / .48 / .76 / .76 |
| **Qwen3.5-9B** | T1 / T2 / T3 / T4 | .635 / .485 / .412 / .793 | .651 / .538 / .462 / .846 | .67 / .92 / 1 / 1 | 0 / .047 / .016 / .078 | .008 / .008 / .047 / .222 | **618 / 530 / 558 / 749** | 0 / 0 / .04 / .01 |

- **The 9B thinks about a tenth as long as the 27B** and closes its thinking itself; the 8k budget almost never binds. Flash's kept decisions think 1.8–7k tokens. The cold-start rows would therefore teach the 9B much longer deliberation than it does now. That is the gap the teacher can fill.
- **Format holds:** at most 7.8% malformed replies (T4) and 0–4.7% elsewhere. T4 has the most refusals (22%, mostly out-of-range or illegal edits).

### 2.3 MiMo-V2.6-Distill-Qwen-9B: stopped after 196 decisions (job 776740)

| decisions | malformed (no `ACTION:` line) | of which `<tool_call>` markup | empty thinking | thinking tokens / decision |
|---|---|---|---|---|
| T2: 137 | 36 (26%) | all | 92% | 46 |
| EngiBench: 59 | 54 (92%) | all | 71% | 161 |

- **Cause:** the chat template renders every past assistant turn as `<think>{reasoning_content}</think>` + content, and the generation prompt does not open `<think>`.
  - The harness never puts past thinking in the context. That is a fixed rule of the shared prompt, and the teacher rows' prefixes are built the same way.
  - Every past turn therefore reads `<think></think>`, and the model stops thinking.
  - Its agentic tuning (Terminal-Bench, SWE, Toolathlon) makes it answer with `<tool_call><function=mcp__…>` markup although no tools are offered.
- **Why it was stopped:** under the existing pipeline MiMo neither thinks nor keeps the reply format. Making it fit would change the shared prompt (keeping past reasoning) that the teacher rows, measurement and B1 all use. The arm was stopped so the GPU went to the Qwen3.5-9B held-out rerun.

## 3. Measured: held-out simulators (EngiBench Beams2D / HeatConduction2D)

PENDING

## 4. Pipeline fit

**Architecture.** Both candidates have the same architecture as the current base (`config.json`):
- class `Qwen3_5ForConditionalGeneration`, 248k vocabulary;
- hybrid layers, one full-attention layer per three Gated-DeltaNet layers.

| | Qwen3.8-27B (current base) | Qwen3.5-9B / MiMo-V2.6-Distill |
|---|---|---|
| layers (full attention + GDN) | 64 (16 + 48) | 32 (8 + 24) |
| hidden size | 5120 | 4096 |
| heads: query / KV (head dim) | 24 / 4 (256) | 16 / 4 (256) |
| GDN heads: key / value | n/a | 16 / 32 |
| KV per token | 64 KB | 32 KB |
| bf16 weights | ≈ 54 GB | ≈ 19 GB |

### 4.1 Re-rendering the Flash rows (`dopt/rows.py`) for a growing family set

- **What a row stores.** A row stores the stored request `messages` (template-free) plus the teacher's reasoning and content.
  - `rows.py` builds `prompt_ids = render_ids(tok, messages)` from them with the student's tokenizer.
  - It encodes the completion as `reasoning + "\n</think>\n\n" + content + "<|im_end|>"`.
- **Qwen3.5-9B: no code change.** 40 stored Flash requests (10 per family) were re-rendered with each tokenizer (`code/rows_rerender.py`, `code/render_diff.py`).
  - Prompt: the only difference from the 27B render is the 27B template's default system line "Reasoning effort is set to xhigh…". Prompts are therefore 38 tokens shorter.
  - Completion ids are identical on 40/40.
  - The special ids are identical: `<think>` 248068, `</think>` 248069, `<|im_end|>` 248046, and the forced-close ids [198, 248069, 271].
  - So `python -m dopt.cli rows --tokenizer <Qwen3.5-9B snapshot>` rebuilds every row. Measurement and B1 use the same `render_ids`, so they need no change either.
- **MiMo-V2.6-Distill: its own template.**
  - It puts no newline between turns.
  - Past assistant turns render as `<think></think>` + content.
  - The generation prompt ends at `<|im_start|>assistant\n` and does not pre-open `<think>`.
  - Prompts re-render through the same `render_ids`, but the completion must begin with `<think>\n`, since the prompt does not open it. That needs a template-aware prefix in `rows.py`, plus stripping the leading tag from logged thinking in `llm.py` and in the B1 rollout.
- **New families need no change to rows or RL.**
  - Rows are built per family from whatever teacher episodes exist. The per-family quota and the strata are generic.
  - A new family enters with its records and teacher episodes: the SLIC, sky130 and LOADBench sources into T1, or a reported-apart domain.
  - The B1 prefix pool reads any registered family. EngiBench was added here as a harness family (`dopt/families/engibench2d.py`) without touching the episode, prompt, score or client code.
  - The tokenizer is the same 248k Qwen BPE as the 27B, so domain text (numbers, netlists, density maps) tokenizes exactly as it does now. Nothing in the template is domain-specific.
- **Context.**
  - The native window is 262,144 tokens with no RoPE scaling. The shared serving length stays 131,072, and the largest prompt seen is 93k (T3).
  - At 32 KB per token, a 100k-token prompt holds 3.2 GB of KV, half of what the 27B needs. On one A40 the server reported 656,902 KV tokens at 0.90 utilisation.
  - A future domain with longer printouts can raise `MAX_MODEL_LEN` toward 262k without changing the model.

### 4.2 LoRA or full fine-tune at 9B
- **Full fine-tune fits.** Memory on 4×H100-80GB, sharded by FSDP over 4 GPUs:
  - bf16 weights 19 GB + gradients 19 GB + fp32 Adam moments 77 GB + fp32 master 39 GB ≈ 155 GB, or about 39 GB per GPU;
  - that leaves about 40 GB per GPU for activations, with gradient checkpointing and Ulysses SP ≤ 4 (16 query heads, 4 KV heads, 16/32 GDN heads).
- **LoRA r64 (the planned recipe) carries over unchanged.**
  - It uses veRL's `model.lora.merge=true` path, which PR #7014 fixed for Qwen3.5-27B (design_v2 L404).
  - The reference is the base with the adapter off (design_v2 L360).
  - The lr follows LoRA Without Regret, as design_v2 L376 already does.
  - The cold start is small (≤ 750 rows per family), which is the regime where that source puts LoRA level with a full fine-tune.
- **Full fine-tuning would add** a separate frozen reference copy (about 19 GB per replica) and a second weight-sync path. It buys nothing the plan needs.

### 4.3 veRL 4f8f090a
- B1 is built for `Qwen3_5ForConditionalGeneration` (`../dopt_b1/read_verl.md` L256: the export keeps that layout for veRL and vLLM).
  - veRL ships `examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh`.
  - GDN under Ulysses runs through fla context parallelism (read_verl L286).
- Both candidates have this class and the same layer types, so the B1 image (veRL 4f8f090a, vLLM 0.29.0, transformers 5.12.1, fla 0.5.2) loads them as it loads the 27B. Only the sizes in the config change.
- One trace-specific note: trace's A40 nodes run driver 545.23 (CUDA 12.3). The CUDA 13 `vllm-openai:v0.29.0` image does not start there, so this scout served from vLLM 0.29.0's `+cu129` wheel (torch 2.13.0+cu129) with trace's `cuda/12.8` nvcc for FlashInfer JIT. Orchard's H100s run the image as is.

### 4.4 GPU hours on Orchard 4×H100
These are scaled from the 27B cost model (design_v2 §8, central case k = 2, s = 0.6, 88 min per update). Each phase scales with weight bytes (decode, sync) or FLOPs per token (prefill, training), both about 1/3 of the 27B's.

| phase | 27B (design_v2 §8) | 9B (scaled) |
|---|---|---|
| decode (3.5M tokens) | about 20 min (TP4) | about 7 min (4 TP1 replicas) |
| prefill with caching | about 7 min | about 2.5 min |
| training (gpg, LoRA, 17.4M tokens) | 47–70 min | 16–23 min |
| weight sync, sleep/wake | 3–5 min | 1–2 min |
| **per update** | **about 88 min** | **about 30 min** |
| contrast groups per day | about 1,250 | about 3,700 (above spec §10's 2,000 line) |
| 100 updates | ≈ 590 GPU-h | ≈ 200 GPU-h |

- **Cold-start SFT** (≤ 3,000 rows, 2 epochs, LoRA r64): 27B about 4–5 h on 4×H100 (evidence.md); 9B about 1.5–2 h, i.e. 6–8 GPU-h. A full fine-tune is about 2–2.5 h.
- **One heldout measurement** (40 problems × 3 seeds): 27B about 6 h; 9B about 2 h, since one H100 serves a replica.
- **RL length:** no fixed length (owner rule: stop on a flat training-progress rule).

## 5. Recommendation

PENDING

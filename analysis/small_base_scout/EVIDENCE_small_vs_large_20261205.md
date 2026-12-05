# 9B line: evidence pack for the small-vs-large question (2026-12-05 00:20, drc clock)

Facts only. Sources are the files named in each section and drc `/home/wxu/dopt_9b` as read at 23:55-00:20 (drc clock). "not measured"
marks what has no measurement. The round-2 heldout result is not in this pack (j2951 is running; its arm started 23:53, round 1's took 92 min). Round-2 result (01:35): `sft9b/RESULTS_r2_seed0.md`.

## (a) Round 1 on the v4 heldout problems (seed 0; `sft9b/RESULTS_seed0.md`)

10 heldout problems per family, B 40, think budget 8,000. SFT 9B and base 9B: 10 episodes each (seed 0). Base 27B: 30 episodes (3 seeds).
Paired = method − base 9B per problem: mean (se, W/T/L).

| family | base 9B S_B (se) | SFT 9B r1 S_B (se) | base 27B S_B (se) | SFT − base 9B dS_B | 27B − base 9B dS_B | share of the 9B→27B gap closed by r1 |
|---|---|---|---|---|---|---|
| T1 | .494 (.094) | .653 (.096) | .719 (.053) | +.159 (.083, 9/0/1) | +.225 (.076, 10/0/0) | 71% |
| T2 | .547 (.034) | .656 (.041) | .740 (.043) | +.108 (.044, 8/0/2) | +.193 (.037, 10/0/0) | 56% |
| T3 | .474 (.023) | .635 (.031) | .772 (.014) | +.162 (.031, 10/0/0) | +.299 (.025, 10/0/0) | 54% |
| T4 | .430 (.051) | .574 (.035) | .831 (.027) | +.145 (.067, 9/0/1) | +.401 (.068, 10/0/0) | 36% |

| family | refused / decision: base 9B · SFT · 27B | invalid / decision: base 9B · SFT · 27B | thinking tokens / decision: base 9B · SFT · 27B | feasible@B: base 9B · SFT · 27B |
|---|---|---|---|---|
| T1 | .080 · .030 · .015 | .106 · .030 · .037 | 535 · 1,918 · 6,942 | .80 · .90 · 1.00 |
| T2 | .005 · .030 · .000 | .030 · .030 · .005 | 532 · 1,573 · 6,485 | 1.00 · 1.00 · 1.00 |
| T3 | .019 · .022 · .006 | .094 · .045 · .106 | 640 · 2,790 · 6,892 | 1.00 · 1.00 · 1.00 |
| T4 | .197 · .369 · .050 | .256 · .369 · .090 | 673 · 2,418 · 7,093 | .90 · 1.00 · 1.00 |

T4 SFT refusals: 153 of 415 decisions; 68 footprints closer than 1 mm, 30 on the cold-plate rail clamp zone, the rest wrong argument counts or invalid region names.

**Flash teacher on these heldout problems: not measured** (no Flash episodes exist on them). The only teacher-vs-model
measurement is on train problems (`REPORT.md` §2, seed 0, same harness):

| family (n train problems) | Flash S_B | base 27B S_B | base 9B S_B | Flash − 27B dS_B (se) | Flash − 9B dS_B (se) |
|---|---|---|---|---|---|
| T1 (3) | .658 | .653 | .651 | +.005 (.006) | +.007 (.016) |
| T2 (12) | .754 | .725 | .538 | +.029 (.034) | +.216 (.037) |
| T3 (3) | .918 | .859 | .462 | +.059 (.030) | +.456 (.040) |
| T4 (3) | .966 | .977 | .846 | −.009 (.034, n 2) | +.120 (.091) |

The 27B is level with Flash on these train problems; using the 27B as the teacher level on heldout is an inference, not a measurement.

## (b) Round 2 training (drc j2950; `run2/metrics.jsonl`, `rows_r2/RESULT.md`)

| | round 1 (run1e1c) | round 2 (run2) |
|---|---|---|
| init | base + fresh LoRA r64 / α32 | run1e1c/final, AdamW restarted |
| rows | 2,937 (750 / 750 / 687 / 750) | 6,236 (1,559 per family; 2,937 round-1 rows + 3,299 new) |
| tokens (prompt + completion) | 59.6M | 133.9M |
| supervised tokens | 8.78M | 18.19M |
| optimizer steps (16 rows) | 184 | 390 |
| training time | 22,390 s (6.2 h) | 49,687 s (13.8 h); wall 09:59:38 → 23:49:03 |
| throughput, prompt + completion | 2,662 tok/s | 2,694 tok/s |
| peak GPU memory | 37.4-63.6 GiB | 34.2-63.6 GiB |
| loss, supervised per-token NLL (token-weighted, first → last 40-step windows) | 0.979 → 0.886 | 0.864 → 0.807-0.835 (windows 0.864 / 0.859 / 0.851 / 0.839 / 0.835 / 0.822 / 0.817 / 0.823 / 0.807 / 0.835) |
| adapter | sha1 ad58a396bb98 | sha1 bc7411c161db |

Round 2 used 6,236 of the 7,339 eligible v4 Flash rows under 65,536 tokens (the 14 h cap left out T1 225, T2 415, T3 167,
T4 296). 164 T3 rows over 65,536 tokens are not used in any round.

## (c) Round 3 data (`sft9b/rows_r3/RESULT.md`; Flash 9B set manifest on drc `rows_r3/src/manifest.jsonl`)

Source: the 649-episode DeepSeek-V4.1-Flash set made for the 9B (trace job 777545, harness session, 12-04). Same 200 v4 train
problems as rounds 1-2, new seeds (s1-s3, s101-s104). Replay on trace 649/649.

| family | episodes | teacher cost (sum of per-episode cost_usd) | new rows (repair / improve) | round-2 left-out rows added | rows | tokens |
|---|---|---|---|---|---|---|
| T1 | 137 | $17.25 | 2,737 (974 / 1,763) | 225 | 2,962 | 62.5M |
| T2 | 182 | $4.51 | 3,468 (330 / 3,138) | 415 | 3,883 | 42.8M |
| T3 | 147 | $10.87 | 2,985 (346 / 2,639) | 167 | 3,152 | 118.4M |
| T4 | 183 | $3.54 | 3,285 (255 / 3,030) | 296 | 3,581 | 47.7M |
| all | 649 | $36.17 | 12,475 (1,905 / 10,570) | 1,103 | 13,578 | 271.5M |

- New vs rounds 1-2: all 12,475 rows come from new trajectories; 0 repeat a round-1/2 (episode, decision) key. No new problems.
  Repair rows: 1,905 new against 539 in the whole v4 supply (round 2's eligible repair rows).
- Spend on the copies superseded at the 11:05 credit stop is not in the $36.17 sum: not measured here.
- One pass: 849 steps of 16 rows; 28.0 h at round 2's 2,694 tok/s.
- After round 3 every eligible Flash row of both sets (≤ 65,536 tokens) will have been trained at least once. More teacher
  rows need new teacher spend.

## (d) Measured throughput and memory on drc GPU 4 (RTX PRO 6000 Blackwell, 97,887 MiB = 95.6 GiB)

**Generation** (vLLM 0.29, base bf16 + SFT adapter served as LoRA, util 0.90, KV 2,090,983 tokens, two-request client, prefix caching):

| run | mean running sequences | generation tok/s (mean) | prompt tok/s (mean) |
|---|---|---|---|
| round-1 eval (both arms, 06:50-09:08) | 33 | 731 | 4,698 |
| round-2 eval (23:53-, so far) | 39 | 1,010 | 3,883 |
| train-pool episodes (09:25-09:44, then stopped) | 71 | 1,525 | 4,016 |

- Sessions per hour: the round-1 SFT arm ran 40 episodes × 40 decisions = 1,600 decisions in 91.7 min at 40 concurrent
  episodes = 1,047 decisions/h; the arm's end is set by its slowest episode.
- Merged-weight serving (no LoRA): not measured.

**Training**: 2,662-2,694 tok/s (prompt + completion), LoRA r64 on 248 text-tower modules (173.1M params), one GPU,
gradient checkpointing, rows up to 65,536 tokens, no CPU offload. Peak 34-64 GiB, so ~32 GiB above the measured peak.

**Memory headroom (arithmetic unless marked)**
- Larger LoRA: r128 doubles the LoRA parameters to ~346M; at 16 B/param (fp32 weights, grads, Adam) that adds ~2.8 GB. Fits
  the measured headroom by arithmetic; not measured.
- Full fine-tune: the snapshot is 19 GB bf16 (~9.5B params with the vision tower). bf16 weights + grads 38 GB, fp32 Adam
  moments 76 GB (+ fp32 master weights 38 GB) = 114-152 GB before activations: over the card. Offloading the optimizer to
  host RAM needs ~76-114 GB; drc has 93 GiB RAM in total, 46 GiB available at 00:12 (measured). 8-bit or paged optimizers:
  not measured.
- drc host: 24 CPUs; 104 GB free disk on `/`.

**RL rollouts per hour on this GPU** (one B1 update = 128 prefixes × 4 siblings = 512 sessions ≈ 1,024 decisions):
- rollout phase: 1,024 decisions at the measured 1,047/h ≈ 59 min; at 1,525 tok/s with ~2,575 tokens per decision
  (2,175 thinking = round-1 SFT mean, + ~400 answer, assumed) ≈ 29 min.
- training phase: ~21.1M tokens per update (estimated from the 27B run's rows) / 2,694 tok/s ≈ 2.2 h. veRL's training
  rate on this GPU is not measured.
- ≈ 2.7-3.2 h per update, 7-9 updates per day (estimate from the rates above).

## (e) What a 9B B1 run needs from the B1 code (`rl9b/PORT_1GPU.md`, plan only, nothing installed)

Measured already: chain-check job 180171 ran Qwen3.5-9B through the real `b1_stage.sh` and trainer on one H100 with a
fresh LoRA (496 LoRA keys = the same 248 modules as the SFT adapter); weight sync + wake 55-58 s, checkpoint 39-46 s per
update; the actor process used 98-107 GB of host RAM.

Model-specific items:
1. **Presence penalty.** The 9B measurement sampler is T 1.0 / top-p .95 / top-k 20 / presence 1.5 (27B: T 0.6, no
   penalty). B1 generates thinking and answer in one request, which with a penalty > 0 penalises answer tokens for
   repeating thinking tokens. Matching measurement needs the two-request generation of `dopt/llm.py` in
   `agent_loop.py`. Patch not written.
2. **SFT start.** Loading a PEFT adapter as the start has never run in B1, and the SFT adapter's module-name regex mapping
   onto veRL's module tree is not verified. The path that has run is a fresh LoRA, so the plan merges the SFT adapter
   into the base (CPU, ~36 GB RAM) and trains a fresh r64 / α128 LoRA. The plan names run1e1c; after round 3 the start
   would be run3/final.
3. **EOS ids and template** come from the 9B snapshot's `generation_config.json` and tokenizer files. No code change.

One-GPU items (not model-specific):
- TP 1, SP 1, 131,072 tokens per micro-batch with activation offload. The key is not verified at veRL 4f8f090a.
- vLLM util 0.80 with sleep mode; `max_num_seqs` 96.
- **drc environment:**
  - a separate veRL venv (veRL needs transformers < 5.13; `vllm_drc` has 5.17.0);
  - a flash-attn 2.8.3 sm_120 build (not verified);
  - triton fused kernels on sm_120 (not verified).
- **Host RAM:** 98-107 GB was measured on the H100 node; drc has 93 GiB in total. Whether the process needs that much on drc
  is not measured.
- **Prefix pool:** built from the SFT model's own train episodes (200 problems, seed 0). The 12-04 train-pool run on GPU 4 was
  stopped after 19 min when RL prep was withdrawn, so these episodes do not exist yet.
- No per-update logic depends on GPU count (data-parallel degree is 1 in both layouts).

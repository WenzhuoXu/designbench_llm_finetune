# 9B cold-start SFT: run and seed-0 measurement (2026-12-04)

## SFT run (drc GPU 4, job j2944, script dopt9b_sft_v2c.sh)

- Base Qwen/Qwen3.5-9B @ c202236235762e1c871ad0ccb60c8ee5ba337b9a; LoRA r64 α32 on all text-tower linear layers (248 modules, 173.1M params).
- Rows: rows_9b.jsonl (sha1 cabc91fa6c6f), 2,937 rows (T1 750, T2 750, T3 687, T4 750) from the 200 Flash teacher train episodes per recipe_v2, re-rendered with the 9B tokenizer, rows over 65,536 tokens dropped.
- 1 epoch = 184 steps, 16 rows per step (last step 9), per-row mean loss over the target, no truncation; lr 1e-4, 10 warm-up steps, cosine to 0.
- Infra: causal-conv1d 1.7.0 built for sm_120 (check_cc.py PASS, max abs diff 0.031 vs PyTorch reference), CPU offload only above 70,000 tokens (never hit); 2,233 tok/s, GPU at 100% / 600 W.
- 00:35:00 → 06:48:50 (6 h 14 min), rc 0. Loss (per-row mean / per token): step 1 1.191 / 1.093, step 92 0.857 / 0.917, step 184 0.805 / 0.858. Grad norm 0.15-0.29; peak memory 42.8-62.3 GiB.
- Adapter: drc /home/wxu/dopt_9b/run1e1c/final (sha1 ad58a396bb98); full checkpoints ckpt/step_{00050,00100,00150,00184}.

## Seed-0 measurement (drc GPU 4, vLLM on 127.0.0.1, dopt9b_measure.sh)

v4 heldout: v4.1 T1/T3, v4.1 T4 rev 2 (log q), v4 T2; 10 problems per family, B 40, think budget 8,000, answer cap 1,024,
T 1.0, top-p .95, top-k 20, presence 1.5. SFT arm 06:50-08:22, base arm 08:24-09:08; 40/40 episodes verified per arm.
SFT 9B and base 9B are seed 0 only; base Qwen3.8-27B and the gates are the existing 3-seed episodes (the table title's
"3 seeds" refers to them). No Flash teacher episodes exist on these problems.

Below is drc /home/wxu/dopt_9b/meas/compare_s1.md as written at 09:08:37.

S at the scale of record (dopt.rescore). Paired = method - base Qwen3.5-9B per problem: mean (se, W/T/L, n); objective paired as the log ratio of per-problem seed-median final objectives, > 0 = better than base Qwen3.5-9B.

## T1 (10 problems; objective uW, min)

| method | problems / episodes | S_20 (se) | S_B (se) | dS_20 vs ref | dS_B vs ref | feasible@B | objective@B median | objective log gain vs ref | thinking tok / decision | forced close (think-budget hit) | malformed / decision | refused / decision | invalid / decision | calls used / episode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT 9B (cs1) | 10 / 10 | 0.519 (0.117) | 0.653 (0.096) | +0.065 (0.059, 6/2/2, 10) | +0.159 (0.083, 9/0/1, 10) | 0.90 | 36.74 | +0.612 (0.213, 7/0/0, 7) | 1918 | 0.008 | 0.000 | 0.030 | 0.030 | 40.0 |
| base Qwen3.5-9B | 10 / 10 | 0.454 (0.087) | 0.494 (0.094) | - | - | 0.80 | 95.31 | - | 535 | 0.005 | 0.026 | 0.080 | 0.106 | 40.0 |
| base Qwen3.8-27B | 10 / 30 | 0.592 (0.081) | 0.719 (0.053) | +0.138 (0.069, 8/0/2, 10) | +0.225 (0.076, 10/0/0, 10) | 1.00 | 30.9 | +0.559 (0.227, 7/0/1, 8) | 6942 | 0.737 | 0.022 | 0.015 | 0.037 | 40.0 |
| Flash teacher | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| gate:evo | 10 / 30 | 0.292 (0.080) | 0.302 (0.082) | -0.162 (0.093, 1/2/7, 10) | -0.192 (0.110, 1/2/7, 10) | 0.57 | 34.73 | -0.252 (0.184, 1/0/4, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:greedy | 10 / 30 | 0.328 (0.088) | 0.355 (0.086) | -0.125 (0.113, 1/2/7, 10) | -0.139 (0.128, 1/2/7, 10) | 0.70 | 83.1 | -0.216 (0.129, 1/0/6, 7) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:phi_select | 10 / 30 | 0.293 (0.080) | 0.328 (0.086) | -0.161 (0.092, 1/2/7, 10) | -0.166 (0.119, 1/2/7, 10) | 0.63 | 83.91 | -0.245 (0.149, 1/0/5, 6) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:uniform | 10 / 30 | 0.298 (0.081) | 0.305 (0.083) | -0.155 (0.097, 1/2/7, 10) | -0.189 (0.114, 1/2/7, 10) | 0.57 | 56.72 | -0.387 (0.131, 0/0/5, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |

## T2 (10 problems; objective , max)

| method | problems / episodes | S_20 (se) | S_B (se) | dS_20 vs ref | dS_B vs ref | feasible@B | objective@B median | objective log gain vs ref | thinking tok / decision | forced close (think-budget hit) | malformed / decision | refused / decision | invalid / decision | calls used / episode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT 9B (cs1) | 10 / 10 | 0.545 (0.040) | 0.656 (0.041) | +0.034 (0.039, 6/1/3, 10) | +0.108 (0.044, 8/0/2, 10) | 1.00 | 181.1 | +0.184 (0.068, 8/0/2, 10) | 1573 | 0.005 | 0.000 | 0.030 | 0.030 | 40.0 |
| base Qwen3.5-9B | 10 / 10 | 0.511 (0.028) | 0.547 (0.034) | - | - | 1.00 | 151 | - | 532 | 0.003 | 0.025 | 0.005 | 0.030 | 40.0 |
| base Qwen3.8-27B | 10 / 30 | 0.650 (0.042) | 0.740 (0.043) | +0.140 (0.033, 10/0/0, 10) | +0.193 (0.037, 10/0/0, 10) | 1.00 | 181.5 | +0.238 (0.072, 10/0/0, 10) | 6485 | 0.545 | 0.005 | 0.000 | 0.005 | 40.0 |
| Flash teacher | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| gate:evo | 10 / 30 | 0.298 (0.080) | 0.347 (0.078) | -0.213 (0.067, 0/4/6, 10) | -0.200 (0.077, 2/2/6, 10) | 0.73 | 151.3 | +0.014 (0.062, 3/0/5, 8) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:greedy | 10 / 30 | 0.311 (0.081) | 0.422 (0.077) | -0.199 (0.067, 3/1/6, 10) | -0.125 (0.075, 4/0/6, 10) | 0.83 | 162 | +0.112 (0.071, 7/0/2, 9) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:phi_select | 10 / 30 | 0.270 (0.082) | 0.328 (0.068) | -0.241 (0.071, 0/4/6, 10) | -0.219 (0.071, 0/4/6, 10) | 0.77 | 139.4 | -0.053 (0.028, 3/0/6, 9) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:uniform | 10 / 30 | 0.264 (0.084) | 0.269 (0.083) | -0.247 (0.073, 0/4/6, 10) | -0.278 (0.082, 0/4/6, 10) | 0.53 | 143.8 | -0.029 (0.052, 1/0/5, 6) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |

## T3 (10 problems; objective kg, min)

| method | problems / episodes | S_20 (se) | S_B (se) | dS_20 vs ref | dS_B vs ref | feasible@B | objective@B median | objective log gain vs ref | thinking tok / decision | forced close (think-budget hit) | malformed / decision | refused / decision | invalid / decision | calls used / episode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT 9B (cs1) | 10 / 10 | 0.550 (0.035) | 0.635 (0.031) | +0.135 (0.036, 9/0/1, 10) | +0.162 (0.031, 10/0/0, 10) | 1.00 | 1286 | +0.188 (0.038, 10/0/0, 10) | 2790 | 0.072 | 0.022 | 0.022 | 0.045 | 40.0 |
| base Qwen3.5-9B | 10 / 10 | 0.415 (0.038) | 0.474 (0.023) | - | - | 1.00 | 1475 | - | 640 | 0.010 | 0.075 | 0.019 | 0.094 | 40.0 |
| base Qwen3.8-27B | 10 / 30 | 0.670 (0.019) | 0.772 (0.014) | +0.255 (0.036, 10/0/0, 10) | +0.299 (0.025, 10/0/0, 10) | 1.00 | 1012 | +0.311 (0.043, 10/0/0, 10) | 6892 | 0.737 | 0.100 | 0.006 | 0.106 | 40.0 |
| Flash teacher | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| gate:evo | 10 / 30 | 0.250 (0.083) | 0.251 (0.084) | -0.165 (0.055, 0/2/8, 10) | -0.223 (0.069, 1/1/8, 10) | 0.50 | 1652 | -0.040 (0.014, 0/0/5, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:greedy | 10 / 30 | 0.251 (0.084) | 0.253 (0.084) | -0.163 (0.055, 1/2/7, 10) | -0.221 (0.070, 0/2/8, 10) | 0.50 | 1621 | -0.035 (0.016, 0/0/5, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:phi_select | 10 / 30 | 0.250 (0.083) | 0.251 (0.084) | -0.164 (0.055, 0/2/8, 10) | -0.223 (0.069, 0/2/8, 10) | 0.50 | 1681 | -0.050 (0.017, 0/0/5, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:uniform | 10 / 30 | 0.250 (0.083) | 0.250 (0.083) | -0.165 (0.055, 0/2/8, 10) | -0.224 (0.069, 0/2/8, 10) | 0.50 | 1684 | -0.060 (0.015, 0/0/5, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |

## T4 (10 problems; objective USD, min)

| method | problems / episodes | S_20 (se) | S_B (se) | dS_20 vs ref | dS_B vs ref | feasible@B | objective@B median | objective log gain vs ref | thinking tok / decision | forced close (think-budget hit) | malformed / decision | refused / decision | invalid / decision | calls used / episode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SFT 9B (cs1) | 10 / 10 | 0.384 (0.085) | 0.574 (0.035) | +0.017 (0.083, 7/0/3, 10) | +0.145 (0.067, 9/0/1, 10) | 1.00 | 1.211 | +2.328 (0.586, 9/0/0, 9) | 2418 | 0.039 | 0.000 | 0.369 | 0.369 | 40.0 |
| base Qwen3.5-9B | 10 / 10 | 0.366 (0.056) | 0.430 (0.051) | - | - | 0.90 | 9.589 | - | 673 | 0.002 | 0.059 | 0.197 | 0.256 | 40.0 |
| base Qwen3.8-27B | 10 / 30 | 0.748 (0.032) | 0.831 (0.027) | +0.382 (0.082, 10/0/0, 10) | +0.401 (0.068, 10/0/0, 10) | 1.00 | 0.1612 | +4.017 (0.557, 9/0/0, 9) | 7093 | 0.737 | 0.040 | 0.050 | 0.090 | 40.0 |
| Flash teacher | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| gate:evo | 10 / 30 | 0.250 (0.083) | 0.251 (0.084) | -0.116 (0.044, 0/3/7, 10) | -0.179 (0.066, 0/1/9, 10) | 0.50 | 8.929 | -0.297 (0.065, 0/0/5, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:greedy | 10 / 30 | 0.251 (0.084) | 0.253 (0.084) | -0.115 (0.044, 1/2/7, 10) | -0.176 (0.066, 0/1/9, 10) | 0.50 | 8.786 | -0.200 (0.030, 0/0/5, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:phi_select | 10 / 30 | 0.250 (0.083) | 0.250 (0.083) | -0.116 (0.044, 0/3/7, 10) | -0.180 (0.066, 0/1/9, 10) | 0.50 | 9.996 | -0.389 (0.072, 0/0/5, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |
| gate:uniform | 10 / 30 | 0.250 (0.083) | 0.250 (0.083) | -0.116 (0.044, 0/3/7, 10) | -0.180 (0.066, 0/1/9, 10) | 0.50 | 10.13 | -0.447 (0.064, 0/0/5, 5) | - | - | 0.000 | 0.000 | 0.000 | 40.0 |

## T4 refusals of the SFT arm (153 of 415 decisions, each charged a call)

68 component footprints closer than 1 mm; 30 footprints on the cold-plate rail clamp zone; the rest wrong argument
counts (SET_REGION_K, ADD_SPREADER, MOVE_SINK) or invalid region names.

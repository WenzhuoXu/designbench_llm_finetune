# Trainer gaps: readout from stored files (12-24)

Asked by the coordinator on `methods_20261224/M_model.md` §2. CPU only, no model run. "gpk1" is stage 14's run directory `gpk1g` (28 updates).

## Findings

1. **About a third of an RL adapter reaches the merged weights.** The part of dW that the bf16 merge carries is .307 (pkb1, 18 updates), .319 (fcr1, 17) and .361 (gpk1, 28). 11 to 13 % of the entries change at all.
2. **Most of what the merged weights do gain is rounding error.** The cosine between the merged change and dW is .48 to .52, so 73 to 77 % of the merged change's squared norm is orthogonal to dW.
3. **The sampler lags the trainer inside a run.** At the in-run sync of gpk1 the carried part is .061 at update 1, .180 at 6, .251 at 12 and .361 at 28.
4. **The sampled and the trained policy differ by about .087 nats per token from update 1.** `actor/ppo_kl` is .085 to .088 at updates 1 to 3 of pkb1 and fcr1. The KL to the start policy at the last update is .0009 (pkb1) and .0022 (fcr1).
5. **gpk1's log cannot give that number.** It ran with `bypass_mode: false`, so its `ppo_kl` compares the trainer with itself. Its mean |rollout − trainer| log-prob is .196 at update 1; the same quantity is .164 in pkb1 and .167 in fcr1.
6. **The length series do not follow the sign of the mean advantage across the three runs.** fcr1's length-weighted mean advantage is negative in all 17 updates, and its think length rose 4 %. pkb1's is near zero, and its think length rose 11 %. Three runs with different starts and credit do not test the mechanism.

`M_model.md` estimated a carried share of 14 to 52 %. The measured values lie inside that range.

## Readout 1: what the bf16 merge carries

For every adapter target W (bf16) of the start checkpoint:

- dW = (alpha / r) B A in fp32, with alpha / r = 2.
- m = bf16(fp32(W) + dW), the operation of `merge_sft_adapter.py`. The rollout sync does the same: `transformer_impl.py::_merged_lora_per_tensor_param` merges in fp32 and sends `.to(torch.bfloat16)`.
- Grid step = distance between neighbouring bf16 values at W, 2^(floor(log2 |W|) − 7).

Columns: norm ratio = ||m − W||² / ||dW||²; cos = cosine of (m − W) and dW; carried along dW = <m − W, dW> / ||dW||².

All 248 target modules, 6,918,504,448 entries. RMS of W is .0133 and the median grid step is 6.10e-5.

| adapter on its start | updates | RMS dW | RMS dW / RMS step | entries changed | norm ratio | cos | carried along dW |
|---|---|---|---|---|---|---|---|
| pkb1 step 18 on merged_imp1g17 | 18 | 6.01e-6 | .078 | 10.9 % | .404 | .483 | .307 |
| fcr1 step 17 on merged_pkb1g18 | 17 | 6.30e-6 | .082 | 11.4 % | .420 | .492 | .319 |
| gpk1g step 1 on merged_fcr1g17 | 1 | 1.18e-6 | .015 | 2.2 % | .080 | .214 | .061 |
| gpk1g step 6 | 6 | 3.42e-6 | .045 | 6.3 % | .238 | .368 | .180 |
| gpk1g step 12 | 12 | 4.85e-6 | .063 | 8.9 % | .332 | .436 | .251 |
| gpk1g step 28 | 28 | 7.23e-6 | .094 | 13.1 % | .473 | .524 | .361 |

- The recomputed merge equals the stored `merged_pkb1g18` and `merged_fcr1g17` in every entry. The step 28 merge and the in-run syncs are recomputed; no merged copy of them is stored.
- `in_proj_b` carries the most (.41 to .49 at the final steps) and `mlp.down_proj` the least (.21 to .25). Full tables are at the end.
- These are shares of the weight change. The effect on the sampled tokens is not measured here.

## Readout 2: stage logs

Definitions:

- `actor/ppo_kl`: mean over trained on-policy tokens of (rollout log-prob − trainer log-prob), before the update's optimizer step (`dopt_rl/losses.py`).
- Length-weighted mean advantage: `critic/advantages/mean`, the token mean over the batch the actor trains on. In pkb1 and fcr1 that batch is exactly the trained rows. In gpk1 it also holds the anchor and chain rows, and the values are the loss coefficients times N (`trainer_gpk1.py`), so its size does not compare with the other two.
- Think tokens: mean over all live learner decisions of the stored rollout sessions, trained or not.

| updates 1 / 2 / 3 | pkb1 | fcr1 | gpk1g |
|---|---|---|---|
| ppo_kl per token | .0852 / .0870 / .0867 | .0879 / .0869 / .0878 | about 0 by construction |
| mean abs. log-prob difference | .1637 / .1677 / .1651 | .1667 / .1680 / .1684 | .1961 / .2053 / .2017 |

The absolute difference is `actor/logratio_abs` in pkb1 and fcr1, and `training/rollout_logprobs_diff_mean` in gpk1. Over the full runs ppo_kl stays between .085 and .092 (pkb1) and between .086 and .094 (fcr1).

| run | think tokens, first 6 updates | last 6 updates | updates with negative mean advantage |
|---|---|---|---|
| pkb1 | 2,737 | 3,040 | 11 of 18 |
| fcr1 | 3,612 | 3,744 | 17 of 17 |
| gpk1g | 3,485 | 3,495 | 15 of 27 logged |

Starts are redrawn every update, so single-update differences include the start mix. fcr1's update 1 folder holds 916 sessions instead of 512, so its row mixes more than one attempt. gpk1's metrics line for update 8 is not in the log.

Window of the stop rule: `scripts/progress_rule.py` defaults to 24, and `run_98p_fcr1.sh` sets `DOPT_B1_PR_WINDOW=6`.

## The adapter-served sampler (mpr1, built 12-24)

mpr1's rollout sync and its held-out measurement serve the start's own bf16 weights plus the adapter as a vLLM LoRA module. This is veRL's stock path (`lora.merge: false`) at the pin 4f8f090a with vLLM 0.29.0. The base output and the LoRA output are added per layer, as in the trainer's PEFT forward.

Measured on one H100 with gpk1g step 28 on `merged_fcr1g17` and mpr1's engine settings (64 sequences, .75 of the GPU):

| | adapter served | bf16 weights only |
|---|---|---|
| reply tokens per second at full batch | 2,362 | 2,859 |
| draws whose thinking closed within 6,051 tokens | 211 of 256 | 218 of 256 |

- **Weights:** the loaded LoRA slots carry .999996 of dW, and the rest is 4.9e-6 of its squared norm (the adapter's own bf16 cast). The merge carried .361.
- **Application:** with the adapter scaled x 8, its per-token log-prob effect in vLLM against PEFT has slope .992 and correlation .990 over 6,519 tokens. The RMS gap between the engines is .032 with the adapter and .033 without it. This run used vLLM in eager mode.
- **At the adapter's real size** the effect (.024 per token, mean absolute) is close to the engines' own difference (.013 to .014), so the same comparison gives slope .515 and correlation .530. That run alone does not show agreement; the x 8 run is the evidence.
- **veRL issue 6782** (no end token at r 64, alpha 128, vLLM 0.20.2) does not show here: the adapter-served engine closes its thinking about as often as the bf16 one, and it applies the adapter as PEFT does.
- **Speed:** 17 % fewer tokens per second than bf16.
- **Log-prob gap:** on 8 replies, vLLM and the PEFT forward differ by .013 per token (mean absolute) on the same start weights. The rollout-trainer gap of readout 2 is .16 to .20. The bench used Hugging Face's forward and prompt log-probs, not veRL's trainer and its rollout log-probs, so it does not locate the source of that gap.
- **Not run yet:** veRL's own adapter sync inside a training job. The bench loaded the adapter from its file through veRL's `_update_weights`; the transfer from a live trainer first runs in mpr1, whose log prints the carried share.

Scripts: `mpr1_prep/build/{lora_path,lora_ext,lora_apply}.py`; output in `R9/mpr1_build/lora_path/` (`lora.json`, `bf16.json`, `apply.json`, `hf.json`).

## Sources

Orchard, `R9 = /project/community/wxu2/dopt_b1_9b`:

- Adapters: `R9/pkb1_eval/adapter_step18`, `R9/fcr1_eval/adapter_step17`, `R9/gpk1g_eval/adapter_step28`. gpk1g steps 1, 6 and 12 come from Drive `dopt_backup/orchard/project/dopt_b1_9b/gpk1g/ckpt_gpk/global_step_{1,6,12}/actor`, converted with `convert_verl_lora.py`.
- Starts and merges: `R9/merged_imp1g17`, `R9/merged_pkb1g18`, `R9/merged_fcr1g17`.
- Logs: `R9/pkb1/logs/train_gpg.log`, `R9/fcr1/logs/train_gpg.log`, `R9/gpk1g/logs/train_gpk.log`; sessions in `R9/{pkb1,fcr1}/rollouts_gpg` and `R9/gpk1g/rollouts_gpk`.
- Scripts: `gpk1_prep/readouts/trainer_gaps_merge.py`, `trainer_gaps_merge.sh`, `trainer_gaps_logs.py`; raw output in `R9/mpr1_build/gaps/`.

## Per-update series

**pkb1**

| update | ppo_kl | kl_loss | length-weighted mean advantage | rows trained | mean response tokens (trained rows) | mean think tokens (all live decisions) | think ended at budget | live decisions |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.0852 | 9.93e-05 | +0.0027 | 384 | 3288 | 2663 | 0.039 | 1371 |
| 2 | 0.0870 | 2.12e-04 | +0.0008 | 408 | 2999 | 2655 | 0.024 | 1367 |
| 3 | 0.0867 | 2.99e-04 | -0.0074 | 416 | 3475 | 2726 | 0.036 | 1378 |
| 4 | 0.0900 | 3.82e-04 | +0.0005 | 440 | 3393 | 2744 | 0.035 | 1380 |
| 5 | 0.0874 | 4.52e-04 | -0.0068 | 440 | 3232 | 2852 | 0.039 | 1376 |
| 6 | 0.0878 | 5.49e-04 | -0.0042 | 408 | 3043 | 2780 | 0.040 | 1368 |
| 7 | 0.0888 | 6.13e-04 | -0.0036 | 408 | 3711 | 2903 | 0.045 | 1369 |
| 8 | 0.0871 | 6.49e-04 | +0.0055 | 384 | 3522 | 2986 | 0.033 | 1376 |
| 9 | 0.0906 | 6.85e-04 | +0.0039 | 424 | 3461 | 2867 | 0.029 | 1363 |
| 10 | 0.0919 | 7.15e-04 | +0.0077 | 408 | 3416 | 2959 | 0.044 | 1369 |
| 11 | 0.0888 | 7.60e-04 | -0.0028 | 368 | 3349 | 2876 | 0.042 | 1370 |
| 12 | 0.0863 | 8.00e-04 | +0.0056 | 416 | 3542 | 2946 | 0.042 | 1373 |
| 13 | 0.0872 | 8.12e-04 | -0.0049 | 416 | 3670 | 2872 | 0.041 | 1374 |
| 14 | 0.0863 | 8.46e-04 | -0.0022 | 416 | 3786 | 3244 | 0.056 | 1368 |
| 15 | 0.0857 | 8.37e-04 | -0.0023 | 424 | 3286 | 2877 | 0.034 | 1354 |
| 16 | 0.0871 | 8.63e-04 | -0.0009 | 440 | 3655 | 2903 | 0.041 | 1375 |
| 17 | 0.0864 | 8.86e-04 | -0.0017 | 408 | 3708 | 3167 | 0.053 | 1368 |
| 18 | 0.0872 | 8.91e-04 | -0.0011 | 408 | 3630 | 3175 | 0.045 | 1372 |

**fcr1**

| update | ppo_kl | kl_loss | length-weighted mean advantage | rows trained | mean response tokens (trained rows) | mean think tokens (all live decisions) | think ended at budget | live decisions |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.0879 | 9.91e-05 | -0.0259 | 372 | 3578 | 3617 | 0.074 | 2775 |
| 2 | 0.0869 | 2.15e-04 | -0.0163 | 546 | 3410 | 3493 | 0.058 | 1714 |
| 3 | 0.0878 | 3.25e-04 | -0.0224 | 645 | 3661 | 3517 | 0.057 | 1730 |
| 4 | 0.0860 | 5.14e-04 | -0.0301 | 539 | 3931 | 3785 | 0.084 | 1626 |
| 5 | 0.0889 | 8.74e-04 | -0.0144 | 631 | 3629 | 3462 | 0.066 | 1594 |
| 6 | 0.0860 | 1.10e-03 | -0.0269 | 542 | 4075 | 3797 | 0.096 | 1642 |
| 7 | 0.0898 | 1.21e-03 | -0.0165 | 677 | 3830 | 3769 | 0.077 | 1685 |
| 8 | 0.0905 | 1.44e-03 | -0.0333 | 668 | 3812 | 3837 | 0.095 | 1741 |
| 9 | 0.0878 | 1.63e-03 | -0.0207 | 620 | 3824 | 3684 | 0.070 | 1668 |
| 10 | 0.0870 | 1.75e-03 | -0.0197 | 623 | 3594 | 3768 | 0.092 | 1671 |
| 11 | 0.0881 | 1.94e-03 | -0.0214 | 654 | 4019 | 3788 | 0.089 | 1731 |
| 12 | 0.0902 | 2.18e-03 | -0.0084 | 689 | 3762 | 3729 | 0.094 | 1656 |
| 13 | 0.0889 | 2.11e-03 | -0.0257 | 802 | 4149 | 3791 | 0.082 | 1723 |
| 14 | 0.0912 | 2.10e-03 | -0.0244 | 596 | 4210 | 3751 | 0.081 | 1695 |
| 15 | 0.0939 | 2.25e-03 | -0.0280 | 829 | 4234 | 3793 | 0.078 | 1749 |
| 16 | 0.0941 | 2.20e-03 | -0.0129 | 679 | 3878 | 3705 | 0.090 | 1656 |
| 17 | 0.0934 | 2.18e-03 | -0.0149 | 626 | 3697 | 3692 | 0.093 | 1696 |

**gpk1g**

| update | ppo_kl | kl_loss | length-weighted mean advantage | rows trained | mean response tokens (trained rows) | mean think tokens (all live decisions) | think ended at budget | live decisions |
|---|---|---|---|---|---|---|---|---|
| 1 | see text | 1.35e-05 | -0.0034 | 532 | 3565 | 3363 | 0.063 | 1896 |
| 2 | see text | 2.86e-05 | -0.0006 | 534 | 3718 | 3584 | 0.069 | 1863 |
| 3 | see text | 3.98e-05 | +0.0011 | 533 | 3463 | 3548 | 0.056 | 1760 |
| 4 | see text | 4.39e-05 | -0.0018 | 534 | 3653 | 3651 | 0.078 | 1906 |
| 5 | see text | 4.88e-05 | -0.0004 | 538 | 3197 | 3232 | 0.055 | 1789 |
| 6 | see text | 5.22e-05 | -0.0102 | 532 | 3819 | 3529 | 0.070 | 1913 |
| 7 | see text | 5.73e-05 | +0.0003 | 531 | 3615 | 3423 | 0.056 | 2090 |
| 8 | see text | not in log | not in log | not in log | not in log | 3497 | 0.071 | 1962 |
| 9 | see text | 6.27e-05 | -0.0048 | 528 | 3355 | 3289 | 0.054 | 1881 |
| 10 | see text | 6.35e-05 | +0.0055 | 527 | 3504 | 3530 | 0.068 | 1965 |
| 11 | see text | 6.55e-05 | -0.0035 | 529 | 3656 | 3634 | 0.089 | 1924 |
| 12 | see text | 6.59e-05 | -0.0046 | 535 | 3521 | 3466 | 0.083 | 1939 |
| 13 | see text | 6.73e-05 | -0.0028 | 533 | 3557 | 3529 | 0.074 | 1911 |
| 14 | see text | 6.79e-05 | -0.0048 | 533 | 3259 | 3259 | 0.065 | 1842 |
| 15 | see text | 7.40e-05 | -0.0074 | 534 | 3512 | 3531 | 0.078 | 1838 |
| 16 | see text | 7.63e-05 | +0.0005 | 533 | 3535 | 3469 | 0.076 | 1867 |
| 17 | see text | 7.62e-05 | -0.0026 | 530 | 3379 | 3375 | 0.074 | 1857 |
| 18 | see text | 7.79e-05 | +0.0069 | 527 | 3652 | 3561 | 0.089 | 1929 |
| 19 | see text | 7.30e-05 | +0.0015 | 531 | 3726 | 3685 | 0.077 | 1959 |
| 20 | see text | 8.16e-05 | -0.0004 | 529 | 3528 | 3610 | 0.089 | 1895 |
| 21 | see text | 7.20e-05 | +0.0014 | 535 | 3521 | 3601 | 0.084 | 1912 |
| 22 | see text | 7.38e-05 | +0.0010 | 527 | 3561 | 3513 | 0.080 | 1900 |
| 23 | see text | 7.42e-05 | +0.0024 | 532 | 3504 | 3574 | 0.086 | 1871 |
| 24 | see text | 9.12e-05 | -0.0067 | 534 | 3622 | 3548 | 0.081 | 1902 |
| 25 | see text | 7.73e-05 | -0.0010 | 531 | 3425 | 3424 | 0.074 | 1875 |
| 26 | see text | 7.71e-05 | +0.0064 | 538 | 3432 | 3442 | 0.072 | 1890 |
| 27 | see text | 8.33e-05 | +0.0008 | 536 | 3633 | 3476 | 0.067 | 1905 |
| 28 | see text | 8.39e-05 | +0.0045 | 539 | 3338 | 3505 | 0.078 | 1877 |

## Per module kind

**pkb1 step 18**

| module kind | modules | RMS W | RMS dW | RMS grid step | RMS dW / RMS step | entries changed | norm ratio | cos | carried along dW |
|---|---|---|---|---|---|---|---|---|---|
| all | 248 | 0.0133 | 6.01e-06 | 7.67e-05 | 0.078 | 10.9 % | 0.404 | 0.483 | 0.307 |
| linear_attn.in_proj_a | 24 | 0.0192 | 6.67e-06 | 0.000111 | 0.060 | 9.3 % | 0.381 | 0.469 | 0.290 |
| linear_attn.in_proj_b | 24 | 0.013 | 6.81e-06 | 7.5e-05 | 0.091 | 15.7 % | 0.536 | 0.563 | 0.413 |
| linear_attn.in_proj_qkv | 24 | 0.0174 | 6.2e-06 | 0.0001 | 0.062 | 8.3 % | 0.332 | 0.437 | 0.252 |
| linear_attn.in_proj_z | 24 | 0.0159 | 6.35e-06 | 9.18e-05 | 0.069 | 9.4 % | 0.373 | 0.463 | 0.283 |
| linear_attn.out_proj | 24 | 0.0156 | 6.67e-06 | 9.01e-05 | 0.074 | 10.6 % | 0.357 | 0.452 | 0.270 |
| mlp.down_proj | 32 | 0.0113 | 3.91e-06 | 6.51e-05 | 0.060 | 8.5 % | 0.280 | 0.398 | 0.210 |
| mlp.gate_proj | 32 | 0.0121 | 6.59e-06 | 6.93e-05 | 0.095 | 13.0 % | 0.456 | 0.514 | 0.347 |
| mlp.up_proj | 32 | 0.0116 | 6.55e-06 | 6.69e-05 | 0.098 | 13.2 % | 0.455 | 0.513 | 0.346 |
| self_attn.k_proj | 8 | 0.0147 | 6.85e-06 | 8.48e-05 | 0.081 | 12.4 % | 0.416 | 0.490 | 0.316 |
| self_attn.o_proj | 8 | 0.0171 | 6.74e-06 | 9.83e-05 | 0.069 | 10.2 % | 0.339 | 0.440 | 0.256 |
| self_attn.q_proj | 8 | 0.0156 | 6.56e-06 | 8.95e-05 | 0.073 | 10.5 % | 0.390 | 0.474 | 0.296 |
| self_attn.v_proj | 8 | 0.0202 | 6.19e-06 | 0.000116 | 0.053 | 8.1 % | 0.318 | 0.429 | 0.242 |

**fcr1 step 17**

| module kind | modules | RMS W | RMS dW | RMS grid step | RMS dW / RMS step | entries changed | norm ratio | cos | carried along dW |
|---|---|---|---|---|---|---|---|---|---|
| all | 248 | 0.0133 | 6.3e-06 | 7.67e-05 | 0.082 | 11.4 % | 0.420 | 0.492 | 0.319 |
| linear_attn.in_proj_a | 24 | 0.0192 | 7.31e-06 | 0.000111 | 0.066 | 10.1 % | 0.433 | 0.503 | 0.331 |
| linear_attn.in_proj_b | 24 | 0.013 | 7.24e-06 | 7.5e-05 | 0.096 | 16.5 % | 0.581 | 0.589 | 0.449 |
| linear_attn.in_proj_qkv | 24 | 0.0174 | 6.65e-06 | 0.0001 | 0.066 | 8.9 % | 0.356 | 0.454 | 0.271 |
| linear_attn.in_proj_z | 24 | 0.0159 | 6.6e-06 | 9.18e-05 | 0.072 | 9.8 % | 0.383 | 0.470 | 0.291 |
| linear_attn.out_proj | 24 | 0.0156 | 7.14e-06 | 9.01e-05 | 0.079 | 11.3 % | 0.386 | 0.471 | 0.292 |
| mlp.down_proj | 32 | 0.0113 | 4.12e-06 | 6.51e-05 | 0.063 | 8.9 % | 0.296 | 0.410 | 0.223 |
| mlp.gate_proj | 32 | 0.0121 | 6.77e-06 | 6.93e-05 | 0.098 | 13.4 % | 0.465 | 0.519 | 0.354 |
| mlp.up_proj | 32 | 0.0116 | 6.88e-06 | 6.69e-05 | 0.103 | 13.7 % | 0.476 | 0.525 | 0.362 |
| self_attn.k_proj | 8 | 0.0147 | 6.93e-06 | 8.48e-05 | 0.082 | 12.6 % | 0.425 | 0.495 | 0.323 |
| self_attn.o_proj | 8 | 0.0171 | 7.3e-06 | 9.83e-05 | 0.074 | 10.9 % | 0.368 | 0.459 | 0.278 |
| self_attn.q_proj | 8 | 0.0156 | 6.82e-06 | 8.95e-05 | 0.076 | 10.8 % | 0.406 | 0.484 | 0.309 |
| self_attn.v_proj | 8 | 0.0202 | 7.22e-06 | 0.000116 | 0.062 | 9.1 % | 0.370 | 0.464 | 0.282 |

**gpk1g step 1**

| module kind | modules | RMS W | RMS dW | RMS grid step | RMS dW / RMS step | entries changed | norm ratio | cos | carried along dW |
|---|---|---|---|---|---|---|---|---|---|
| all | 248 | 0.0133 | 1.18e-06 | 7.67e-05 | 0.015 | 2.2 % | 0.080 | 0.214 | 0.061 |
| linear_attn.in_proj_a | 24 | 0.0192 | 1.33e-06 | 0.000111 | 0.012 | 2.0 % | 0.071 | 0.200 | 0.053 |
| linear_attn.in_proj_b | 24 | 0.013 | 1.37e-06 | 7.5e-05 | 0.018 | 3.4 % | 0.113 | 0.253 | 0.085 |
| linear_attn.in_proj_qkv | 24 | 0.0174 | 1.23e-06 | 0.0001 | 0.012 | 1.7 % | 0.065 | 0.193 | 0.049 |
| linear_attn.in_proj_z | 24 | 0.0159 | 1.22e-06 | 9.18e-05 | 0.013 | 1.9 % | 0.069 | 0.197 | 0.052 |
| linear_attn.out_proj | 24 | 0.0156 | 1.33e-06 | 9.01e-05 | 0.015 | 2.2 % | 0.073 | 0.203 | 0.055 |
| mlp.down_proj | 32 | 0.0113 | 7.63e-07 | 6.51e-05 | 0.012 | 1.7 % | 0.055 | 0.176 | 0.041 |
| mlp.gate_proj | 32 | 0.0121 | 1.26e-06 | 6.93e-05 | 0.018 | 2.6 % | 0.089 | 0.224 | 0.067 |
| mlp.up_proj | 32 | 0.0116 | 1.31e-06 | 6.69e-05 | 0.020 | 2.8 % | 0.094 | 0.233 | 0.071 |
| self_attn.k_proj | 8 | 0.0147 | 1.37e-06 | 8.48e-05 | 0.016 | 2.6 % | 0.085 | 0.220 | 0.064 |
| self_attn.o_proj | 8 | 0.0171 | 1.37e-06 | 9.83e-05 | 0.014 | 2.1 % | 0.070 | 0.199 | 0.053 |
| self_attn.q_proj | 8 | 0.0156 | 1.31e-06 | 8.95e-05 | 0.015 | 2.2 % | 0.075 | 0.206 | 0.056 |
| self_attn.v_proj | 8 | 0.0202 | 1.39e-06 | 0.000116 | 0.012 | 2.0 % | 0.073 | 0.208 | 0.056 |

**gpk1g step 6**

| module kind | modules | RMS W | RMS dW | RMS grid step | RMS dW / RMS step | entries changed | norm ratio | cos | carried along dW |
|---|---|---|---|---|---|---|---|---|---|
| all | 248 | 0.0133 | 3.42e-06 | 7.67e-05 | 0.045 | 6.3 % | 0.238 | 0.368 | 0.180 |
| linear_attn.in_proj_a | 24 | 0.0192 | 3.67e-06 | 0.000111 | 0.033 | 5.3 % | 0.219 | 0.353 | 0.165 |
| linear_attn.in_proj_b | 24 | 0.013 | 3.94e-06 | 7.5e-05 | 0.053 | 9.4 % | 0.334 | 0.437 | 0.253 |
| linear_attn.in_proj_qkv | 24 | 0.0174 | 3.51e-06 | 0.0001 | 0.035 | 4.8 % | 0.192 | 0.332 | 0.145 |
| linear_attn.in_proj_z | 24 | 0.0159 | 3.56e-06 | 9.18e-05 | 0.039 | 5.4 % | 0.213 | 0.348 | 0.160 |
| linear_attn.out_proj | 24 | 0.0156 | 3.81e-06 | 9.01e-05 | 0.042 | 6.2 % | 0.211 | 0.345 | 0.159 |
| mlp.down_proj | 32 | 0.0113 | 2.22e-06 | 6.51e-05 | 0.034 | 4.8 % | 0.161 | 0.301 | 0.121 |
| mlp.gate_proj | 32 | 0.0121 | 3.72e-06 | 6.93e-05 | 0.054 | 7.5 % | 0.269 | 0.391 | 0.203 |
| mlp.up_proj | 32 | 0.0116 | 3.76e-06 | 6.69e-05 | 0.056 | 7.7 % | 0.273 | 0.395 | 0.206 |
| self_attn.k_proj | 8 | 0.0147 | 3.94e-06 | 8.48e-05 | 0.047 | 7.3 % | 0.249 | 0.376 | 0.188 |
| self_attn.o_proj | 8 | 0.0171 | 3.88e-06 | 9.83e-05 | 0.040 | 5.9 % | 0.201 | 0.337 | 0.151 |
| self_attn.q_proj | 8 | 0.0156 | 3.78e-06 | 8.95e-05 | 0.042 | 6.1 % | 0.230 | 0.362 | 0.174 |
| self_attn.v_proj | 8 | 0.0202 | 3.67e-06 | 0.000116 | 0.032 | 4.9 % | 0.199 | 0.339 | 0.151 |

**gpk1g step 12**

| module kind | modules | RMS W | RMS dW | RMS grid step | RMS dW / RMS step | entries changed | norm ratio | cos | carried along dW |
|---|---|---|---|---|---|---|---|---|---|
| all | 248 | 0.0133 | 4.85e-06 | 7.67e-05 | 0.063 | 8.9 % | 0.332 | 0.436 | 0.251 |
| linear_attn.in_proj_a | 24 | 0.0192 | 5.17e-06 | 0.000111 | 0.047 | 7.4 % | 0.306 | 0.419 | 0.232 |
| linear_attn.in_proj_b | 24 | 0.013 | 5.54e-06 | 7.5e-05 | 0.074 | 13.0 % | 0.456 | 0.515 | 0.348 |
| linear_attn.in_proj_qkv | 24 | 0.0174 | 4.97e-06 | 0.0001 | 0.050 | 6.7 % | 0.269 | 0.393 | 0.204 |
| linear_attn.in_proj_z | 24 | 0.0159 | 5.08e-06 | 9.18e-05 | 0.055 | 7.6 % | 0.302 | 0.416 | 0.228 |
| linear_attn.out_proj | 24 | 0.0156 | 5.37e-06 | 9.01e-05 | 0.060 | 8.6 % | 0.290 | 0.408 | 0.220 |
| mlp.down_proj | 32 | 0.0113 | 3.17e-06 | 6.51e-05 | 0.049 | 6.9 % | 0.227 | 0.358 | 0.171 |
| mlp.gate_proj | 32 | 0.0121 | 5.33e-06 | 6.93e-05 | 0.077 | 10.6 % | 0.376 | 0.465 | 0.285 |
| mlp.up_proj | 32 | 0.0116 | 5.29e-06 | 6.69e-05 | 0.079 | 10.7 % | 0.376 | 0.465 | 0.285 |
| self_attn.k_proj | 8 | 0.0147 | 5.57e-06 | 8.48e-05 | 0.066 | 10.2 % | 0.345 | 0.445 | 0.262 |
| self_attn.o_proj | 8 | 0.0171 | 5.48e-06 | 9.83e-05 | 0.056 | 8.3 % | 0.278 | 0.398 | 0.210 |
| self_attn.q_proj | 8 | 0.0156 | 5.34e-06 | 8.95e-05 | 0.060 | 8.6 % | 0.324 | 0.431 | 0.246 |
| self_attn.v_proj | 8 | 0.0202 | 4.94e-06 | 0.000116 | 0.043 | 6.5 % | 0.259 | 0.386 | 0.196 |

**gpk1g step 28**

| module kind | modules | RMS W | RMS dW | RMS grid step | RMS dW / RMS step | entries changed | norm ratio | cos | carried along dW |
|---|---|---|---|---|---|---|---|---|---|
| all | 248 | 0.0133 | 7.23e-06 | 7.67e-05 | 0.094 | 13.1 % | 0.473 | 0.524 | 0.361 |
| linear_attn.in_proj_a | 24 | 0.0192 | 7.77e-06 | 0.000111 | 0.070 | 10.8 % | 0.438 | 0.505 | 0.334 |
| linear_attn.in_proj_b | 24 | 0.013 | 8.11e-06 | 7.5e-05 | 0.108 | 18.5 % | 0.630 | 0.615 | 0.488 |
| linear_attn.in_proj_qkv | 24 | 0.0174 | 7.4e-06 | 0.0001 | 0.074 | 9.9 % | 0.388 | 0.473 | 0.295 |
| linear_attn.in_proj_z | 24 | 0.0159 | 7.59e-06 | 9.18e-05 | 0.083 | 11.2 % | 0.436 | 0.503 | 0.332 |
| linear_attn.out_proj | 24 | 0.0156 | 7.96e-06 | 9.01e-05 | 0.088 | 12.6 % | 0.418 | 0.490 | 0.317 |
| mlp.down_proj | 32 | 0.0113 | 4.76e-06 | 6.51e-05 | 0.073 | 10.3 % | 0.333 | 0.436 | 0.252 |
| mlp.gate_proj | 32 | 0.0121 | 8.03e-06 | 6.93e-05 | 0.116 | 15.7 % | 0.537 | 0.560 | 0.410 |
| mlp.up_proj | 32 | 0.0116 | 7.82e-06 | 6.69e-05 | 0.117 | 15.6 % | 0.529 | 0.555 | 0.404 |
| self_attn.k_proj | 8 | 0.0147 | 8.23e-06 | 8.48e-05 | 0.097 | 14.8 % | 0.492 | 0.535 | 0.375 |
| self_attn.o_proj | 8 | 0.0171 | 8.11e-06 | 9.83e-05 | 0.082 | 12.1 % | 0.401 | 0.480 | 0.303 |
| self_attn.q_proj | 8 | 0.0156 | 7.94e-06 | 8.95e-05 | 0.089 | 12.6 % | 0.466 | 0.521 | 0.355 |
| self_attn.v_proj | 8 | 0.0202 | 7.04e-06 | 0.000116 | 0.061 | 9.0 % | 0.348 | 0.449 | 0.265 |

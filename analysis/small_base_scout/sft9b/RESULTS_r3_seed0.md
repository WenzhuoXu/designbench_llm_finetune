# 9B SFT round 3: seed-0 heldout measurement (2026-12-06) and the RL starting-point readings

## Round 3 (drc j2968)

- Init: run2/final (sha1 bc7411c161db), AdamW restarted.
- Data: 13,578 rows (sha1 5d176e3ce9b1); 849 steps of 16 rows, one pass.
- Schedule: lr 1e-4, 10 warm-up steps, cosine.
- Ran 01:39:36 on 12-05 → 05:34:28 on 12-06 (27.9 h), rc 0.
- Supervised per-token NLL (token-weighted 40-step windows): 0.830 at the start, 0.779–0.797 over the last 400 steps.
- Adapter: drc `/home/wxu/dopt_9b/run3/final`, sha1 072eadbc1d5d. Drive copy `drc/home/dopt_9b/run3/final` with READY.

## Measurement (drc j3058, `dopt9b_eval_r3.sh` / `dopt9b_measure_r3.sh`)

- Same 40 v4 heldout problems, settings and harness as rounds 1–2. Method cs3_qwen35_9b, seed 0.
- Every other arm uses its existing episodes.
- Ran 05:36:19 → 07:28:36; 40/40 episodes verified.
- Full table: drc `/home/wxu/dopt_9b/meas_r3/compare_s1.md` and `rescore_s1.md`; Drive `drc/home/dopt_9b/meas_r3`.

### Paired, per family (per problem, at the scale of record: T1–T3 linear q, T4 log q): mean (se, W/T/L)

| family | r3 − base 9B dS_B | r3 − r2 dS_B | r3 − r2 dS_20 | r3 − r1 dS_B | 27B − r3 dS_B | share of the base-9B→27B S_B gap closed: r1 → r2 → r3 |
|---|---|---|---|---|---|---|
| T1 | +.252 (.081, 10/0/0) | +.072 (.079, 5/0/5) | +.016 (.088, 4/0/6) | +.093 (.109, 5/0/5) | −.027 (.038, 6/0/4) | 71% → 80% → 112% |
| T2 | +.262 (.048, 10/0/0) | +.036 (.058, 6/0/4) | +.049 (.064, 6/0/4) | +.154 (.050, 8/0/2) | −.070 (.054, 4/0/6) | 56% → 117% → 136% |
| T3 | +.272 (.025, 10/0/0) | +.054 (.031, 7/0/3) | +.050 (.030, 7/0/3) | +.110 (.030, 9/0/1) | +.027 (.022, 6/0/4) | 54% → 73% → 91% |
| T4 | +.124 (.090, 9/0/1) | −.066 (.055, 2/0/8) | +.006 (.028, 5/1/4) | −.021 (.051, 3/0/7) | +.277 (.069, 10/0/0) | 36% → 47% → 31% |
| all 40 | +.227 (.033, 39/0/1) | +.024 (.029, 20/0/20) | +.030 (.028, 22/1/17) | +.084 (.034, 25/0/15) | +.052 (.032, 26/0/14) | 51% → 73% → 81% |

**T4_board_0044.**
- Round 3 never reached a feasible design: 24 solves and 16 refused decisions in 40 calls, S_B 0.
- The other arms on the same problem: base .443, r1 .382, r2 .525, 27B .874.
- This one problem accounts for −.053 of the T4 r3 − r2 mean.
- On the other nine T4 problems, r3 − r2 is −.015 (se .024, 2 wins / 7 losses).

### Per arm

| family | S_B: base 9B · r1 · r2 · r3 · 27B | S_20: base · r1 · r2 · r3 · 27B | refused / decision: base · r1 · r2 · r3 · 27B | invalid / decision: base · r1 · r2 · r3 · 27B | thinking tok / decision: base · r1 · r2 · r3 · 27B | forced close r3 | feasible@B r3 |
|---|---|---|---|---|---|---|---|
| T1 | .494 · .653 · .675 · .747 · .719 | .454 · .519 · .588 · .604 · .592 | .080 · .030 · .030 · .017 · .015 | .106 · .030 · .030 · .017 · .037 | 535 · 1,918 · 2,064 · 2,383 · 6,942 | .017 | 1.00 |
| T2 | .547 · .656 · .773 · .810 · .740 | .511 · .545 · .664 · .713 · .650 | .005 · .030 · .000 · .012 · .000 | .030 · .030 · .000 · .012 · .005 | 532 · 1,573 · 1,720 · 2,375 · 6,485 | .015 | 1.00 |
| T3 | .474 · .635 · .691 · .745 · .772 | .415 · .550 · .599 · .649 · .670 | .019 · .022 · .020 · .018 · .006 | .094 · .045 · .047 · .033 · .106 | 640 · 2,790 · 2,836 · 3,076 · 6,892 | .072 | 1.00 |
| T4 | .430 · .574 · .619 · .553 · .831 | .366 · .384 · .463 · .469 · .748 | .197 · .369 · .268 · .235 · .050 | .256 · .369 · .268 · .244 · .090 | 673 · 2,418 · 2,814 · 2,589 · 7,093 | .035 | .90 |
| all 40 | .486 · .630 · .690 · .714 · .766 | .436 · .499 · .579 · .609 · .665 | | | | | |

The gates (evo, greedy, phi_select, uniform) have not changed since round 1 and remain below base 9B in every family. The Flash teacher has no episodes on these problems.

## RL starting-point readings (`/storage/wxu/qwen4/scripts/start_readings.py`, existing heldout episodes, seed 0)

How the table was made:
- The 27B rows are its 10 seed-0 episodes per family from `meas/ref/v4_heldout_base`.
- Base 9B is `meas/runs/base`, r2 is `meas_r2/runs/sft`, and r3 is `meas_r3/runs/sft`.
- The thinking budget is 8,000 tokens per decision and the call budget is 40.
- "closed" is the share of decisions that closed their own thinking. "budget" is the share forced closed at the 8,000-token budget. "im_end" is the share that ended without closing.
- start_readings also prints an S_B column. That value comes from the episode footers and is left out here; the rescored table above is the value of record.

| arm | family | decisions | think tok / dec | closed | budget | im_end | calls / ep | ends before budget | malformed / dec | refused / dec | improve hit / dec | repair ends feasible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base 9B | T1 | 424 | 538 | .995 | .002 | .002 | 40.0 | 0 | .026 | .080 | .302 | .600 |
| base 9B | T2 | 403 | 531 | .998 | .002 | 0 | 40.0 | 0 | .025 | .005 | .468 | 1.000 |
| base 9B | T3 | 414 | 639 | .990 | .007 | .002 | 40.0 | 0 | .075 | .019 | .348 | 1.000 |
| base 9B | T4 | 512 | 679 | .998 | .002 | 0 | 40.0 | 0 | .059 | .197 | .117 | .800 |
| base 9B | all | 1,753 | 602 | .995 | .003 | .001 | 40.0 | 0 | .047 | .083 | .295 | .850 |
| r2 | T1 | 404 | 2,060 | .995 | .005 | 0 | 40.0 | 0 | 0 | .030 | .188 | .800 |
| r2 | T2 | 401 | 1,718 | .993 | .007 | 0 | 40.0 | 0 | 0 | 0 | .435 | 1.000 |
| r2 | T3 | 402 | 2,834 | .930 | .070 | 0 | 40.0 | 0 | .027 | .020 | .248 | 1.000 |
| r2 | T4 | 406 | 2,814 | .961 | .039 | 0 | 40.0 | 0 | 0 | .268 | .209 | 1.000 |
| r2 | all | 1,613 | 2,358 | .970 | .030 | 0 | 40.0 | 0 | .007 | .080 | .270 | .950 |
| r3 | T1 | 407 | 2,385 | .983 | .017 | 0 | 40.0 | 0 | 0 | .017 | .222 | 1.000 |
| r3 | T2 | 402 | 2,380 | .985 | .015 | 0 | 40.0 | 0 | 0 | .012 | .368 | 1.000 |
| r3 | T3 | 400 | 3,076 | .927 | .072 | 0 | 40.0 | 0 | .015 | .018 | .345 | 1.000 |
| r3 | T4 | 405 | 2,586 | .965 | .035 | 0 | 40.0 | 0 | .010 | .235 | .259 | .800 |
| r3 | all | 1,614 | 2,606 | .965 | .035 | 0 | 40.0 | 0 | .006 | .071 | .298 | .950 |
| 27B | T1 | 503 | 6,911 | .290 | .710 | 0 | 40.0 | 0 | .030 | .012 | .234 | 1.000 |
| 27B | T2 | 405 | 6,642 | .398 | .602 | 0 | 40.0 | 0 | .012 | 0 | .468 | 1.000 |
| 27B | T3 | 400 | 6,991 | .237 | .762 | 0 | 40.0 | 0 | .177 | .005 | .285 | 1.000 |
| 27B | T4 | 428 | 7,420 | .203 | .797 | 0 | 40.0 | 0 | .051 | .072 | .327 | 1.000 |
| 27B | all | 1,736 | 6,992 | .282 | .718 | 0 | 40.0 | 0 | .065 | .022 | .325 | 1.000 |

What the readings show for r3 as a starting point:

- **Thinking.** r3 closes its own thinking on 96.5% of decisions, at about 2,600 tokens. The 27B is forced closed at the 8,000-token budget on 72% of its decisions.
- **Stopping.** No arm ends any episode before the 40-call budget, so these episodes never exercise the choice to stop early.
- **Format.** Malformed replies are 0.6% of r3 decisions.
- **Refusals.** r3's refusals sit in T4: .235 per decision, against .197 for base and .072 for the 27B.
- **Improve hit.** r3 is at .298 per decision, against r2 .270 and base .295. It is lower than base on T2 (.368 vs .468) while its T2 S_B is higher.
- **Repair.** r3 repair episodes end feasible .95 of the time. In T4 it is .80: T4_board_0044 is the repair that stayed infeasible.

## Weights the RL starts from

- **Orchard merge** (182240, preempt; it replaced 181645): `/project/community/wxu2/dopt_b1_9b/merged_run3`, finished 05:42.
  - `merged_run3.SHA1SUMS` sha1: f8392675711f.
  - MERGE.json adapter_sha1: 072eadbc1d5d2c8d522f425108648031b1445b63.
- **Trace merge** (`$S/b1/merged_run3`, used by the train-pool): SHA1SUMS sha1 e00e1f19c924.
- **Comparison:** every safetensors, config and tokenizer file is byte-identical between the two merges. Only MERGE.json differs, in its recorded paths, timing and creation time.
- **drc copy:** fetched from Drive and checked against the trace SHA1SUMS. The 9B RL therefore starts from the same weights that generate the pool.

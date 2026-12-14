# rs1 — RL stage 1 ("reach feasibility") on the new problem sets

Built to the coordinator's specification of 12-13 (items 1-7) and installed on Orchard behind chain stage 86.
State at 21:00 on 12-13: stages `86_zrs1start_9b.sh` (writes the start file by the coordinator's rule), `87_rs1_9b.sh`
(the RL run) and `88_evalrs1_9b.sh` (the one held-out measurement) are in `dopt_sft/stages/`. The coordinator confirmed
the build as installed (21:1x): counts 103 / 14 / 11, the rule's window as coded, own-range division for T1pub|repair
from its first update, the pool as built, strata under 20 as coded.

## What runs

| item | as built |
|---|---|
| machinery | cap1's of record (veRL 4f8f090a): 128 starts x 4 own siblings, 2-call window, repair windows end at first feasibility, estimator c, loss dopt_gpg, LoRA r64 / alpha 128, lr 1e-5, one optimizer step per update, KL 0, sleep-mode vLLM on all four GPUs, `enforce_eager` false |
| length | the standing flat-progress rule (`progress_rule.py`, md5 eaa57592, window 6): first decision after 18 updates; checkpoint every update; `rs1/STOP_REQUEST` honoured; resumable across a chain boundary (exit 75) |
| start states | repair (infeasible-incumbent) only; T1pub 103, T3 14, T4 v4.2 11 of 128; fixed/learner halves 52/51, 7/7, 6/5; UCB; 20-entry minimum for fixed draws |
| pool | `pool_rs1` (sha1 20892ee9…): 1,199 repair prefixes — T1pub 512 on 9 circuits (c0-c3 171/138/111/92), T4 v4.2 355 on 38 problems (303/33/10/9), T3 332 on 146 problems (323/9) |
| reward | `reward.py` unchanged (repair cell) |
| scale seed | `adv_scale_seed_rs1.json`: T3\|repair .982, T4\|repair 1.466; T1pub\|repair takes its own range of its first update |
| harness | one copy, `harness_rs1` (= `lab27/t1c/harness_t1c`: T1pub_analog, T4 -> ThermalEnvR2, T3) |
| start model | one variable: `rs1_prep/START.env`, written on the node by stage `86_zrs1start_9b.sh` right after stage 86 ends (`start_rule.py` + `write_start.sh`); the row read and the choice are kept in `rs1_prep/START_DECISION.txt` |
| measurement | stage 88: T1pub (4), T4 v4.2 (10), T3 (10) held-out, seeds 0-2, paired with the start model's episodes, S_B with the (a) before / (b) after-both-feasible split |

## Start-state counts

A family's share of the 128 = its share of repair-phase decision states at equal episodes per train problem, read as the
repair fraction of an episode's decisions:

| family | repair decisions / decisions | fraction | share | starts |
|---|---|---|---|---|
| T1pub | 759 / 1,080 (27 train episodes of the step-4 model) | .703 | .801 | 103 |
| T3 | 186 / 1,908 (50 episodes in `pool_r3h_9b`) | .097 | .111 | 14 |
| T4 v4.2 | 317 / 4,128 (100 episodes in round 5's rev2 pool) | .077 | .088 | 11 |

Other readings of the same rule give 67 / 29 / 32 (repair entries as they stand in the pool: 759 / 332 / 355) and
24 / 89 / 15 (three episodes on every train problem). The counts are three lines in
`impl_rs1/configs/b1_9b.yaml` (`dopt_fam_counts`, `dopt_fam_fix_lrn`); they can be changed and reinstalled with
`install_rs1.sh` while `dopt_b1_9b/rs1` does not exist.

## Code changed against impl_cap1

- `dopt_rl/pool.py`: family ids come from the config key `dopt_families` (T1pub accepted).
- `dopt_rl/harness_worker.py`: `s_P` may be null on a repair entry (RAFFC has no objective scale).
- `dopt_rl/trainer.py` (`_group_stats`): a cell absent from the scale file is divided by its own range of the update
  from its first update on (cap1 applied S before a new cell's range was stored).
- `scripts/b1_stage_9b.sh`: the stop-rule loop of the stages since cap4 (window 6, DONE only on a rule stop or
  STOP_REQUEST, the step ceiling raised at each phase start), the T1pub solver stack in the environment.
- `scripts/progress_rule.py`: the later stages' copy (`--mode`).
- `scripts/make_pool_rs1.py`: `--phase FAM=repair`, `--asis FAM`, the decision-state counts in `pool_report.json`.
- `configs/b1_9b.yaml`, `configs/adv_scale_seed_rs1.json`.

Everything else is byte-identical to impl_cap1 (`install_rs1.sh` compares the files).

## Held violation on unmeasurable T1pub readings

`reward.py` lines 44-75, unchanged: per limit log1p(min(max(0, −margin), 1000)); a −1e6 sentinel or NaN margin counts
6.9088; a failed solve with no limits reported counts 11 x 6.9088 = 76.0.

## Where the build differs from the specification as written

1. The rule's first decision is after 18 updates (three windows of 6), not 16.
2. The T1pub pool holds seeds 1-2 of the 27 train episodes (the 706-prefix pool); seed 0's nine episodes are on drc only.
3. Strata under the 20-entry minimum have no fixed starts: T4|repair c2 (10) and c3 (9), T3|repair c1 (9).
4. T3 entries are the pool of record's as they are (its add-on initial states come from `train_r3add.jsonl`, not the v4
   train file).
5. Stage 87 waits for `START.env`; stage `86_zrs1start_9b.sh` writes it right after stage 86 ends.
6. With a step-6 start, stored start-model held-out episodes exist for T1pub only (stage 86); stage 88 then measures the
   start model on T4 v4.2 and T3 as well.

## Stage 88 (item 7)

`rs1_prep/eval_rs1.sh`: the last checkpoint's adapter converted and merged on the run's start model in the node's `/tmp`,
four TP1 vLLM servers, `measure_orch_rs1.sh` (lab27 step 6's measurement copy with `harness_rs1` and the arm names from
the caller; cs3's settings), then `readouts_rs1.sh` into `dopt_b1_9b/rs1_eval/tables`:
`pair3_rs1_vs_start_{T1pub,T4,T3}.md` carry S_B, d, (a), (b) with se over problems and over seeds; the stage's target is
(a). Held-out files and cs3's 72 stored episodes are copied to `rs1_prep/heldout` and `rs1_prep/start_ref/cs3`.
Stop: `rs1_eval/STOP`. A chain boundary ends it with 75 and the rerun resumes from the per-decision checkpoints.

T3 is scored on the held-out file of record since 12-13, trace `dopt/data/families/v4.1/T3/heldout_ref20261213.jsonl`
(md5 3616ee6f; the same ten problems, only `reference_class`, `witnesses_private.better` and `witnesses_superseded`
differ from the old file), copied from trace by md5 to `rs1_prep/t3ref` and installed as `rs1_prep/heldout/T3.jsonl`;
rs1's episodes and the start's stored episodes are scored on it alike.

cs3's stored S_B on the three files (from the readout run on the stored episodes): T1pub .371, T4 v4.2 .597
(.604 without T4_board_0044), T3 .633 (.706 under the old T3 file).

## Checked on the login node (no GPU)

- `open_check.sh`: one update's draw = T1pub 26/26/26/25 over c0-c3, T3 14, T4 6 + 5; a T1pub, a T3 and a T4 prefix
  each restore in `harness_rs1` with no mismatch.
- `readouts_rs1.sh` on cs3's stored episodes against themselves: all three families go through, differences 0.
- Not run: any rollout, the trainer change, the stop-rule loop, the merge and conversion steps, the vLLM servers.

## Expected time

Update 1: 32-35 min (training about 18 min for about 1,000 rows; generation 13-15 min with 824 T1pub solves on 48
solver processes; sync and save about 1 min). Not measured. Stage 87 writes `rs1/phase_times_u1.txt` after update 1,
beside cap1's 523 s generation / 1,066 s training.

## Files

- `87_rs1_9b.sh`, `install_rs1.sh`, `SPEC.env(.template)`, `open_check.sh`, `impl_rs1/` — the RL stage.
- `eval_rs1/`: `88_evalrs1_9b.sh`, `eval_rs1.sh`, `readouts_rs1.sh`, `make_measure_rs1.sh`, `install_eval_rs1.sh`,
  `write_start.sh`, `start_rule.py`, `86_zrs1start_9b.sh`, `START.env.cs3`, `START.env.step6`.
- Orchard: `dopt_b1_9b/{impl_rs1,harness_rs1,pool_rs1,rs1_prep}`, `dopt_sft/stages/{86_zrs1start_9b.sh,87_rs1_9b.sh,88_evalrs1_9b.sh}`;
  run directory `dopt_b1_9b/rs1` and `dopt_b1_9b/rs1_eval` are created by the stages.
- Leftovers of the first pool build: `dopt_b1_9b/impl_rs1.replaced_1213_204630`, `pool_rs1.replaced_1213_204630`.

## Start-model rule (coordinator 12-13)

Start = the lab27 step-6 adapter (`lab27/step6/work/run/final`, sha1 taken when the file is written) if and only if, in
stage 86's T1pub paired table against cs3 (`lab27/step6/work/meas/pair3_lab27s6_vs_cs3_T1pub`), the 'mean over seeds'
row for all problems has a before-both-feasible difference that is positive and larger than both of its standard errors
(problems; seeds); otherwise cs3. Stage 86 failed, or the table not there 15 minutes after stage 86 ended: cs3.
Stage `86_zrs1start_9b.sh` applies it (CPU, seconds) so stage 87 starts with no GPU waiting. By hand:
`bash /project/community/wxu2/dopt_b1_9b/rs1_prep/write_start.sh cs3` (or `step6`); it refuses when `START.env` exists.

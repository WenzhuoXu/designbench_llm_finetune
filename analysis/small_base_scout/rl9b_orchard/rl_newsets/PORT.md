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

## Generation time of rs1's updates 1-2 against cap1 (read 12-14 02:20, logs only)

Scope: method and data only. Sources: the session logs of `rs1/rollouts_gpg/step00001`, `step00002` and
`cap1/rollouts_gpg/step00001` (512 sessions each), the step lines of `rs1/logs/train_gpg.log`,
`rs1/checks/d0_orchard-community-4.json`, `scontrol` / `sinfo`. Scripts `genread/timeline.py`, `genread/gen_read.py`
(run on the login node; nothing changed on Orchard, nothing run on the GPUs).

**Cause shown by the logs: sessions wait for a harness worker.** The stage runs 48 harness workers (16 agent-loop
workers x `DOPT_AGENT_THREADS` 3 = (64 CPUs - 16) / 16), one op at a time each. T1pub's ngspice solve takes 30.6 s
of wall at the median under this load (p90 42 s, max 104 s; cpu_s 36 s), against 14.7 s at the median in the node's
own host solver lines; cap1's families took 2.3 s (T1) and under 0.3 s. From +150 s to +540 s of the phase all 48
workers are solving, and every other op (the step of a T3 or T4 session, the end op) queues behind the solves.

| session-seconds of one update (512 sessions) | rs1 update 1 | rs1 update 2 | cap1 update 1 |
|---|---|---|---|
| phase by `timing_s/gen` / first open to last end | 748 / 738 s | 730 / 728 s | 523 / 513 s |
| in a model request | 97,862 (32 %) | 88,548 (28 %) | 174,999 (100 %) |
| waiting for the harness worker before a step | 137,864 (44 %) | 143,685 (46 %) | 101 |
| solving | 25,382 (8 %) | 26,569 (9 %) | 697 |
| waiting for the end op | 49,514 (16 %) | 53,242 (17 %) | 28 |
| solves (T1pub) / solver failures | 924 (790) / 6 | 920 (797) / 11 | 792 / 1 |
| sessions in a request, mean over the phase (peak) | 131 (512) | 121 (512) | 335 (512) |
| sessions solving, mean (peak) | 34 (49) | 36 (49) | 1 (8) |
| sessions waiting for a worker, mean (peak) | 186 (359) | 197 (370) | 0 (2) |

Course of update 1 (means): 0-120 s all 512 sessions are in their first request; 120-240 s 198 in a request, 253
waiting, 47 solving; 240-360 s 72 / 351 / 48; 360-480 s 46 / 310 / 48; 480-600 s 17 / 191 / 46 with 176 waiting for the
end op. Wait before a step: median 150 s, p90 230 s, the same for T3 and T4 sessions as for T1pub. So after the first
wave of replies the four GPUs serve 50-70 requests where cap1 kept 370-480.

Not the cause, by the same logs:
- Tokens per decision (prompt / think / answer): rs1 update 1 T1pub 12,605 / 2,793 / 132, T3 16,028 / 4,174 / 320,
  T4 7,108 / 3,149 / 172, all 12,547 / 2,961 / 154; cap1 update 1 T1 16,320 / 3,839 / 157, T2 3,461 / 1,881 / 111,
  T3 17,045 / 4,206 / 431, T4 10,122 / 2,831 / 179, all 12,366 / 3,240 / 206. Output tokens per update 3.11 M and
  3.03 M against cap1's 3.39 M; cached prompt tokens 6,788 of 12,547 per decision (step line).
- The model side: a request returns sooner in rs1 (latency per decision mean 98 s and 90 s, 35-39 output tokens/s per
  request) than in cap1 (178 s, 18 tokens/s), because fewer run at once.
- Time outside the sessions: 10 s (748 - 738) in update 1, 2 s in update 2, 10 s in cap1.
- Not in the logs: vLLM's own throughput, running / waiting counts and KV-cache use (`VLLM_LOGGING_LEVEL=WARN` in
  the stage's ray environment; 0 such lines in `train_gpg.log`), and the solver's cpu_s without load.

**Floor for this start mix** (103 T1pub, 14 T3, 11 T4 starts x 4 siblings).
- At the present settings: the update's solver wall, 25,400-26,600 s, over 48 workers is 530-555 s of saturated
  solving, and the first solve starts at +80 to +93 s: 610-650 s before the tail (each session's second solve waits
  for its second reply). Measured 738 and 728 s.
- Without the wait: the model side bounds the phase as in cap1. cap1's update 1 produced 3.39 M output tokens in
  513 s; at that rate rs1's 3.03-3.11 M take 460-470 s, about 0.63 of the present phase. Not measured for rs1's mix.

**Setting that removes it: the chain job's CPU count.** The job has 64 logical CPUs (`#SBATCH -c 64` in
`dopt_sft/chain_v3.sh`; the node has 2 x 52 cores x 2 threads = 208 for 8 GPUs), and one update needs 29,300-30,200
cpu-seconds of ngspice, 450-470 s of all 64 CPUs with nothing else running. A larger worker count on the same 64 CPUs
adds no solver capacity (the solve already takes 2.1 x its host-line time). `b1_stage_9b.sh` sets
`DOPT_AGENT_THREADS` from `SLURM_CPUS_ON_NODE` when the stage starts, so only the job's request changes:

| `-c` | harness workers | solver wall / workers (25,400-26,600 s) |
|---|---|---|
| 64 (now) | 48 | 530-555 s |
| 104 (the node's CPUs in proportion to 4 of 8 GPUs) | 80 | 320-330 s |
| 128 | 112 | 230-240 s |

At 104 the solver queue is shorter than the model side's 460-470 s, so the phase is no longer set by it. The QOS
`adv_4gpu_qos` limits GPUs (4) and nodes (1), not CPUs.

**At the 06:52 boundary.** No file a stage reads is involved: `chain_v3.sh` is read by `sbatch` when a chain job
queues its successor (line 33), and the stage reads only `SLURM_CPUS_ON_NODE`. The successor 185745 is already
queued with `cpu=64`; it needs `scontrol update JobId=185745 NumCPUs=... CPUsPerTask=...` (not verified that Orchard
lets a user raise a pending job's CPUs) or a cancel and a new `sbatch --dependency=afterany:185460` after line 6 is
edited; the edit alone reaches the job after 185745. A 104-CPU request with 4 GPUs needs one node with both free: at
02:20 the free CPUs were 90 (community-0), 16, 64, 16 and 22 (community-4, 86 once job 185460 ends), so it can wait
longer in the queue than a 64-CPU one; 86 CPUs give 64 workers (400-415 s of solver wall per update).

## rs1 stopped at checkpoint 8 (12-14 05:15); think budget by family and update

**Stop.** `rs1/STOP_REQUEST` was written at 05:08:33 (think budget reached above .15 for two updates). `b1_stage_9b.sh`
reads the file on its 10-minute watch tick only (line 210) and then stops the trainer at once: tick 05:14:51 ("stopping
phase gpg at step 8"), `DONE` 05:15:21, stage 87 END rc=0 05:15:40. Update 9's rollout had finished at 05:07:04
(progress .149) and its training step was running; that step is not saved. Last checkpoint: 8 (backed up 04:54:46).
Update 9's 512 session logs are in `rollouts_gpg/step00009`; they were generated by the checkpoint-8 policy.

**Stage 88** started at 05:15:40 in the same job (185460): "rs1 step 8 on start 'cs3'", adapter sha1 b144dfb1fd79,
merged at 05:16:47; start-model episodes stored for T1pub, T4 and T3. Job 185460 ends 06:52:35 (USR1 at 06:42:35).

**Think budget (8,000 tokens) reached, share of own decisions** (`reply.think_end == "budget"`; own decisions = those at
or after the session's branch point; 412 T1pub / 56 T3 / 44 T4 sessions per update; read script `genread/think_read.py`):

| update | T1pub | T3 | T4 | all | think tokens per decision, mean (T1pub / T3 / T4 / all) | sessions with a budget end |
|---|---|---|---|---|---|---|
| 1 | .016 | .176 | .095 | .038 | 2,793 / 4,174 / 3,149 / 2,961 | 35 |
| 2 | .022 | .117 | .056 | .033 | 2,824 / 3,453 / 3,136 / 2,906 | 31 |
| 3 | .020 | .194 | .057 | .041 | 2,697 / 3,833 / 3,252 / 2,858 | 39 |
| 4 | .033 | .163 | .087 | .050 | 2,937 / 3,348 / 4,351 / 3,089 | 45 |
| 5 | .050 | .125 | .122 | .063 | 3,171 / 3,032 / 4,404 / 3,248 | 58 |
| 6 | .103 | .266 | .127 | .122 | 3,850 / 4,835 / 4,111 / 3,976 | 111 |
| 7 | .150 | .178 | .213 | .157 | 4,296 / 3,413 / 5,181 / 4,273 | 137 |
| 8 | .196 | .231 | .139 | .195 | 4,650 / 4,457 / 4,700 / 4,634 | 169 |
| 9 (checkpoint 8's policy) | .243 | .209 | .274 | .242 | 4,767 / 3,816 / 5,300 / 4,723 | 178 |

- T1pub carries the rise: 13 budget ends of 823 decisions in update 1, 197 of 811 in update 9; that is 184 of the
  197 additional budget ends between the two updates (T4 +13 on 73-80 decisions, T3 18 and 18). T1pub's median think
  length went from 2,537 to 4,801 tokens, and its mean among naturally closed replies from 2,710 to 3,730.
- T4 rises as well on a small count (7 of 74 to 20 of 73 decisions; mean 3,149 to 5,300 tokens). T3 was at .12-.27
  from the first update with no trend.
- Forced-close share equals the budget share in every cell (a forced close happens only at the budget), except update 8
  T4 where one reply of 79 ended at `<|im_end|>` (forced close .152, budget .139).
- Later own decisions reach the budget more often than the first in the last three updates (update 9: .213 at the
  first own decision, .275 at later ones; T4 .159 / .448 on 44 / 29 decisions).
- Prompt and answer tokens per decision are level (all families: 10,300-12,500 prompt, 148-167 answer).

**Stage 88 at 06:13:36 (table not written yet).** vLLM ready 05:19:27 (160 s load; GPUs without a model from 05:14:51
to 05:19:27 = 4.6 min: trainer stop, checkpoint conversion, merge 41 s, server load). All 72 episodes (4 + 10 + 10
problems x 3 seeds, budget 40 charged calls each) opened at 05:19:45. Finished after 53.9 min: 48 (T1pub 4 of 12, T4 21
of 30, T3 23 of 30). The 24 open episodes have 1-15 charged calls left; the furthest behind are T3_tower_0243 seed 0
(25 of 40), T1pub_Fan_SMC seed 0 (26 of 40) and T4_board_0108 seeds 1-2 (29 of 40), at 109-129 s per charged call so
far, which puts their ends at about 06:33-06:46 at the same pace. The chain's USR1 is at 06:42:35: either the last
episodes end before it and the tables follow in this job, or stage 88 exits 75 with those episodes at their per-decision
checkpoints and job 185745 reruns the stage (merge, server load, the open episodes, readouts). Stage 86, the same 72
episodes on the start model, took 52 min in total. No `.failed` marker. Read script `genread/eval_prog.py`.

**Stage 88's tables (written 06:38:47; stage END rc=0 06:39:11, before the USR1).** The 72 episodes ended at 06:37:28,
77.7 min after they opened (stage 86, the same episodes on the start model: 52 min for the whole stage). rs1 step 8
against cs3's stored episodes, three seeds paired, S_B at B = 40, mean over seeds (se over problems; se over seeds),
problems won / lost (`rs1_eval/tables/pair3_rs1_vs_start_{T1pub,T4,T3}.md`):

| family (problems) | rs1 | cs3 | d | (a) before both feasible (the stage's target) | (b) after |
|---|---|---|---|---|---|
| T1pub (4) | 0.318 | 0.371 | -0.053 (0.062; 0.096) 1/3 | -0.052 (0.059; 0.096) | -0.001 (0.008; 0.012) |
| T4 (10) | 0.613 | 0.597 | +0.016 (0.015; 0.033) 7/3 | -0.022 (0.015; 0.031) | +0.039 (0.011; 0.003) |
| T4 w/o board 0044 (9) | 0.621 | 0.604 | +0.017 (0.017; 0.033) 6/3 | -0.019 (0.017; 0.036) | +0.036 (0.012; 0.006) |
| T3 (10) | 0.641 | 0.633 | +0.008 (0.025; 0.021) 4/6 | +0.020 (0.018; 0.021) | -0.011 (0.010; 0.003) |

- T4 per seed d: +0.082, -0.007, -0.027; part (b) +0.042, +0.041, +0.032. Per episode rs1 makes fewer sheet edits than
  cs3 (13.87 against 20.93, difference -7.07, se 2.29), fewer feasible sheet edits (5.87 against 9.40, -3.53, se 1.21)
  and fewer designs (25.10 against 30.03, -4.93, se 1.08).
- T1pub per seed d: -0.019, +0.094, -0.234. Episodes never feasible by B: rs1 5 of 12 (Sau_CFCC all three seeds,
  Peng_ACBC seed 2, and none on Fan_SMC), cs3 3 of 12 (Fan_SMC seed 1, Sau_CFCC seeds 0-1).
- T3: T3_tower_0243 +0.212 (cs3 never feasible at seed 2); six of ten problems lower, bridge_0155 -0.070 the largest.

**Stage 89 (t4d1).** START 06:39:11 in job 185460; the chain's USR1 came at 06:42:32 during the start rule (rc 75, no
`.failed` marker written; job 185460 COMPLETED 06:42:32). Job 185745 started 06:42:33 on orchard-community-4 (64 CPUs),
queued its successor 186248, and restarted stage 89 at 06:42:34. The start rule's scoring was run again from its
beginning (6.5 min on the node's cores; the 3.3 min of the first pass were not reused):
`t4d1_prep/START_DECISION.txt` 06:49:04, choice rs1: rs1g8 against cs3 on "stage S_40 part (b)" by the kit scorer
(`t4d1_score/tables/score_rs1g8_vs_cs3.md`), 30 pairs, mean +0.0429 (se over problems 0.0145, over seeds 0.0023),
passes. START.env sha1 6bccbe419661: START_NAME=rs1g8, adapter `rs1_eval/adapter_step8` (b144dfb1fd79) on merged_run3.
`t4d1/QUOTAS.json` 06:49:54 from rs1's 8 update lines: p_contrast,rep 0.648, repair 5 (share 5, floor 5), post 12
(share 10, floor 12), sheets 23, bare 24; fixed/learner [3,2] [6,6] [12,11] [12,12], as on PAGE_t4d1.md. Trainer phase
start 06:50:03 (pool_t4d1 3,177 prefixes, harness registry T4 only, `adv_scale` T4|repair 1.466); harness workers up
06:56:35; at 06:57 update 1's generation runs (13 session logs, 22 finisher cache files). GPUs without a model from
06:37:28 to about 06:56: readouts and backups 1.7 min, start rule 3.3 + 6.5 min, merge and trainer start about 7 min.
The only `.failed` marker in `dopt_sft/stages` is 15_base_train_orchard (rc=143, 12-03).

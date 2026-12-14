# t4d1 build page (2026-12-14)

Scope: method and data only.

RL stage "t4d1": T4 discrete choices paid by the finished value of each feasible class the model reaches.
Specification: `analysis/b27_eval_20261207/PLAN_t4disc_20261214.md` (A1-A10), section 4 of
`gemini_discrete_20261214_r2.md`, readouts `analysis/stdeval_eval_20261210/DISCRETE_READOUTS_20261214.md`.
State: built on branch `claude/rl-newsets-build-6e407a`; **installed on Orchard 12-14 01:44 on the coordinator's
order** (section 6), stages 89 and 90 in the chain after 88; rs1 (87) and 88 untouched.

## 1. What was built

| piece | file | what it does |
|---|---|---|
| class key + class value + return | `impl_t4d1/dopt_rl/t4val.py` | class = the kit scorer's own `disc` / `cls_of` (loaded from the kit file, not copied); one hw finish per class from its first raw-feasible design, cached by (problem, design key) in `t4d1/fin_cache`; `F_class = min(finish, raw cost of the class's feasible tree designs)`; `f*` over the whole tree; gain `w(c)[U(f*_t) - U(f*_{t-1})]`; `R0` = sum over the designs descending from the first reply's node (A1, A6); per-board offset (A2); residual threshold (A9) |
| finisher child | `impl_t4d1/dopt_rl/fin_worker.py` | one child process per harness worker runs `fin_t4d1.finish(rec, design)` of the stdeval kit, unchanged (the kit redirects `dopt.families.load_env` and `fin_t4.Model4` in the process that calls it, so it is kept out of the harness worker) |
| harness worker | `impl_t4d1/dopt_rl/harness_worker.py` | step returns the node a reply created and whether it is in the first reply's lineage; `end` runs the valuation on the worker's core (inside the generation phase) and returns the end state's draw class |
| agent loop | `impl_t4d1/dopt_rl/agent_loop.py` | window per cell from `cell_windows`; the session's first row carries `R0` (feasible-phase: the valuation; repair: rs1's reward over the same lineage) |
| estimator g | `impl_t4d1/dopt_rl/adv.py` | `dopt_b1g_advantages` copied unchanged from `impl_cap5fv` |
| trainer | `impl_t4d1/dopt_rl/trainer.py` | `adv_version: t4d1`: only j = 0 rows carry an advantage (estimator g, lam 1, cells `T4|improve`, `T4|repair`); later rows get 0 and are dropped before any model pass; no value-model scale division (A10); KL reference pass (impl_cap5fv2's override); progress record on fixed-pool first replies |
| sampler | `impl_t4d1/dopt_rl/pool.py` | impl_cap5fv's sampler + draw key `T4|improve#post`, the class read from the entry (`cls`), quotas from a file, learner ends admitted with their own class |
| pool builder | `impl_t4d1/scripts/make_pool_t4d1.py` | restores each stored prefix as the harness does (no solve) and flags its class with the function the learner store uses |
| quotas | `impl_t4d1/scripts/quotas_t4d1.py` | r2 1.4's formulas on the pool report and rs1's log |
| configs | `impl_t4d1/configs/{b1_9b_t4d1.yaml, agent_loops_9b_t4d1.yaml, adv_scale_seed_t4d1.json}` | section 2 |
| stage 89 | `t4d1/89_t4d1_9b.sh` (+ `write_start_t4d1.sh`, `start_rule_t4d1.py`, `merge_start_t4d1.sh`, `SPEC.env`) | start rule on the node at the first start, quotas, trainer; USR1 boundary and resume as stage 87 |
| stage 90 | `t4d1/90_evalt4d1_9b.sh` (+ `eval_t4d1.sh`, `score_t4d1.sh`) | 30 held-out episodes of the last checkpoint, then the kit scorer on them and on cs3's 30 stored episodes (CPU); no cs3 run |
| install | `t4d1/install_t4d1.sh` | not run; installs everything but the chain stages unless called with the word `stages` |

Unchanged from rs1 (byte-equal): `reward.py`, `losses.py`, `pairs.py`, `ref_adapter.py`, `b1_stage_9b.sh`,
`progress_rule.py`, `phase_times.py`, `host_solver_check.sh`, `ckpt_backup_loop.sh`; harness `harness_rs1`; prompt.
Two short passes on the Orchard login node ran the new code paths: the valuation on a stored episode (class keys,
lineage, offset; finisher child answering "no quadprog", raw-cost fallback) and the trainer's first-reply advantage
path under the veRL env on synthetic rows.

## 2. Numbers, each with its rule and source

| number | value | rule | source |
|---|---|---|---|
| starts x siblings | 64 x 4 = 256 sessions | r2 1.3 | `b1_9b_t4d1.yaml` `train_batch_size`, `rollout.n` |
| window, feasible phase | k = 2 calls, 3 decisions | A1: 1 + argmax_m p(m)/(1+m), descendant-only table; largest .0276 at m = 1 | `stdeval_eval_20261210/T4D1_ITEMS_20261214.md` item 1 |
| window, repair | 2 calls, 3 decisions | r2 4.3: argmax_k p_feas(k)/k: 0/15, 3/15 (.100), 4/15 (.089), 5/15 (.083), 8/15 by call 8 (.067) | `DISCRETE_READOUTS_20261214.md` section 6, repair-start table |
| call weight | w(c) = .3 + .7 (41 - c)/40 | weight of call c in S_40 | `dopt/score.py`; `t4val.call_weight` |
| log offset per board | 1.8e-5 / 3.4e-5 / 5.6e-5 USD (min / median / max of 48 boards) | A2: 0.01 W/mK x region area (cm2) x FILL_PRICE .25 / (K_CU 390 - k_board) | `fin_t4.py` Q_K; `t4_thermal/env.py` `added_cost`; computed on the pool's boards |
| KL | 0.05, low_var_kl, to the merged start | A3 | `b1_9b_t4d1.yaml` |
| validity term | -0.1 | reward.py, unchanged | `impl_rs1/dopt_rl/reward.py` |
| optimizer | lr 1e-5, LoRA r64 / a128, 1 step per update, token-mean | r2 4.4 | `b1_9b_t4d1.yaml`; `ppo_mini_batch_size` 64 x n 4 = 256 = the most rows an update trains |
| scale seed | `T4|repair` 1.4662; `T4|improve` its own j = 0 range of the first update with 12 contrast rows | A5; estimator g self-seeding | `impl_rs1/configs/adv_scale_seed_rs1.json`; `adv_scale_seed_t4d1.json` |
| value-model scale | none (1.0) | A10 | trainer: no S_fit term in the t4d1 path |
| stop rule | window 6, first decision after 18 updates | standing rule | `progress_rule.py`; record tag `gpg_mix1_t4d1` |
| pool | 48 boards, 3,177 prefixes: `bare` 1,686 (36 boards), `sheets` 522 (510 + 12 initial; 12 boards), `post` 625 (48 boards), `repair` 344 (308 + 36 initial; 36 boards) | A7, A8 (0048: 82 states out, 0070: 79); `post` at class level (amendment of 12-14 to A4) | Orchard `dopt_b1_9b/t4d1_prep/pool_report_t4d1_cls.json` from `lab27/r5work/pool` (train file md5 1e240211) |
| r_rep | 308 / 3,969 = .0776 | repair decision states / all decision states of the 96 stored episodes | same report |
| share_post | 625 / 3,661 = .1707 | `post` states / improve states of the stored episodes | same report |
| n_rep | max(round(64 x .0776) = 5, ceil(12 / (4 p_contrast,rep))) | r2 1.4; p_contrast,rep = mean of `dopt/signal_frac/T4` over rs1's update lines, read at stage 89's first start | rs1 `logs/train_gpg.log` (rs1 has no finished update yet); 5 when p >= .60 |
| n_post | max(round(59 x .1707) = 10, ceil(12 / (4 x .2673)) = 12) = 12 | r2 1.4; floor from p = 19 / 254 (infeasible class changes with a descendant feasible in a class new since the edit within m <= k = 2), p_contrast,post = 1 - (1 - p)^4 | `T4D1_ITEMS_20261214.md` item 1, descendant-only table, class level |
| sheets / bare | 23 / 24 at n_rep 5 | rest half and half; the odd start to the class with more pool entries | `quotas_t4d1.py` |
| fixed / learner slots | half and half per key, odd slot to fixed | rs1's rule | `quotas_t4d1.py` |
| held-out | 10 problems x 3 seeds, file md5 6b967bd3; cs3's 30 stored episodes | plan "Held-out" | Orchard `rs1_prep/heldout/T4.jsonl`, `rs1_prep/start_ref/cs3/T4` |

r2's reference quotas were repair 5, post 11, sheets 24, bare 24; on this pool the class-level post share is .171
and gives 10, so the floor (12) sets n_post: repair 5, post 12, sheets 23, bare 24 at n_rep 5. The quota file is
written at stage 89's first start, when rs1's log supplies p_contrast,rep.

## 3. Finishes per update, from the code

- Finishes run only at the end of a session that opened with a feasible incumbent: (64 - n_rep) x 4 = 236 sessions
  at n_rep 5. A session has at most 2 charged calls, so at most 2 new classes: **at most 472 new finishes per update**.
- Start-tree classes are finished once for the whole stage (cache): the 96 stored episodes hold 768 class-first
  feasible designs in all (median 7 per episode, mean 8.0, most 23). A learner start adds none (its classes were
  finished by the session that produced it).
- One `fin_t4d1` finish, measured by the stdeval session on cs3's 415 stored T4 v4.2 designs (drc, one core each;
  `T4D1_ITEMS_20261214.md` section 2): median 5.4 s; uncharged solves mean 57.5, median 53, p90 96, max 153 (model
  35.8 + family 17.0 + frame 3 + write-out 1.68); 0 errors, 0 refused.
- CPU per update: bound 472 x 5.4 s = 42 core-minutes and 472 x 53 = 25,000 solves at the median cost; over the 48
  harness workers of a 64-core node about 1 min of wall inside generation. At cs3's rate of at-once-feasible class
  changes (223 per 1,200 charged calls) the expectation is 236 x 2 x .186 = 88 finishes = 8 core-minutes. The
  one-time start-tree cost is at most 768 x 5.4 s = 69 core-minutes, spread over the first updates. Reference: cap1's
  update-1 generation 523 s.
- On Orchard cores (one call, `srun --overlap` on the trainer node orchard-community-4 during rs1's update 1, one
  core, through `t4val.finished` -> `fin_worker` -> `fin_t4d1.finish`; board 0005, supplied design #0): 2.89 s of
  finisher time, 52 solves, 5.95 s of wall with the child's start (imports, once per harness worker); cost 5.602 ->
  3.974, residual 1.0e-3 USD, backend `dopt.families.t4_thermal_r2`. At that time the per-update bound is 472 x 2.9 s
  = 23 core-minutes.
- A9 in practice: the logged residual is the write-out term (chi median 1.2e-7 USD); relative residual median 1.4e-4
  of the cost (p90 5.0e-4), by problem 1.1e-4 to 1.8e-4 except held-out board 0051 (3.7e-2, mass limit active), where
  no finished gain below about 4 % of the cost counts (same source). Not measured on the 48 train boards.

## 4. Where the specification could not be built as written, and the reading built

1. **Zero cells.** r2 names `zero_cells` on the three draw classes; A4 makes them draw classes of one cell, and the
   estimator sees cells. Built: `zero_cells: [T4|improve]`.
2. **Repair under A5 + A6.** A5 keeps rs1's reward and scale seed, A6 trains only the first reply with a
   lineage-restricted return. Built: repair `R0` = (1 + omega) x reward-to-go of rs1's per-call reward over the
   replies of the first reply's lineage (estimator c's j = 0 term, so rs1's seed 1.466 is in the same unit), in
   estimator g. r2's "no seed" line is overridden by A5 for repair only.
3. **Scale reference.** With two cells S_ref = median{1.466, improve range}; while the improve range is below it the
   improve return passes unscaled (divisor 1, clip at S_ref) beside the -0.1 validity term.
4. **Which designs are finished.** The plan says only raw-feasible designs the model produced; r2 4.1 includes a
   feasible design #0. Built: r2 4.1 (the supplied design is finished when feasible, so a continuous tweak of it
   earns nothing); no infeasible design, finisher output or witness is finished.
5. **A9 threshold.** Built: a gain whose cost difference is below `residual.total` of the finish of the gaining
   design's class counts 0 and `f*` still moves. A finish with no logged residual (`total` null) applies no threshold;
   a finish that returns no design leaves the raw cost (as the kit scorer does). Both are counted per update
   (`t4d1/fin_resid_missing`, `t4d1/fin_fin_missing`).
6. **First reply without a node** (refused, malformed, unfinished, revisit): `R0` = 0, whatever later replies of
   the session do (A1: "designs descending from its own node").
7. **Improve states outside the three classes** (coordinator's amendment of 12-14 to A4: `post` is at class level,
   an infeasible current design whose sheet materials, rotations or positions differ from its parent's). 230 states
   made infeasible by a position edit moved into `post` (395 -> 625). 840 of the 3,661 stored improve states (23 %)
   are infeasible inside the parent's class (a continuous edit; none diverged): they are not in the pool and such
   learner ends are not admitted.
8. **Training value vs held-out reading.** Training uses r2 4.1's `F_class` (finish of the first design, min with
   raw costs of the class). The kit scorer's `stage` reading uses the finish of the first design only. The held-out
   target is the scorer's reading as delivered.
9. **Standard error over seeds.** The kit scorer's pair file carries the standard error over problems only;
   `start_rule_t4d1.py` computes the seed one from the scorer's per-episode file with the scorer's own `split`.
10. **Start rule.** rs1 started from cs3 (Orchard `rs1_prep/START_DECISION.txt`, 12-14 01:15), so the second bar
    (against cs3 for a step-6 start) does not arise; `write_start_t4d1.sh` exits 4 if rs1's start is anything else.
    If rs1 passes, the start is rs1's last adapter (stage 88's conversion) merged on `merged_run3` in the node's /tmp.
11. **Progress value.** One cell holds the three classes, so the fixed-pool value is the mean `R0` of first replies
    (stratum means, then their mean), without a scale division.
12. **Unused v4 boards** (A8). By the records they are 44 in train groups, of which 42 keep every v4.2 membership
    condition on rev2 (36 headroom starts, 6 repair starts; `T4D1_ITEMS_20261214.md` section 4). No v4.2-format
    record exists for them (rev2 `ordinary` witness, `better` label) and no stored prefixes, so the pool has the 48
    boards; they could enter only as initial states once records exist. The same page puts unused 0087 (-1.67 K) and
    0040 (-4.10 K) in the range of the two boards A8 drops (0048 -0.70 K, 0070 -3.06 K).

## 5. Needed at install (each waits for the order)

- **quadprog** is not in Orchard's bundle python (3.11.18, numpy 2.4.6, glibc 2.28); `fin_t4.py` imports it for its
  QP step. `install_t4d1.sh` installs one wheel into `t4d1_prep/site`, a directory only the finisher processes put on
  their path. This is a package download.
- **Kit.** Taken from the stdeval session unchanged and final (its delivery of 01:50): `fin_t4d1.py` 2cb4a3d0,
  `fin_t4.py` c9154ee6 (the same two files as Orchard `/project/community/wxu2/t4rev2/fin_t4d1/`), `t4d1_score.py`
  d16110cc. The copy in Orchard `t4d1_prep/kit` carries these md5s (`KIT.md5` checked 12-14). `fin_t4d1.py` runs on
  the harness's own `dopt.families.t4_thermal_r2` (present in `harness_rs1`); no other kit module is needed.
- **cs3 side of the held-out.** The stdeval session scored cs3's 30 stored episodes on drc: S_40 raw .597, incumbent
  finish .614, stage .616 (se .037), 259 finishes, 16,085 solves (`T4D1_ITEMS_20261214.md` section 3). Stages 89 and
  90 repeat that scoring on the node's cores with the same scorer (259 finishes, about 23 core-minutes), because the
  pairing reads the scorer's per-episode files beside it.
- **Pool** `dopt_b1_9b/pool_t4d1` is built by the install (about 40 s, one process, no solve); the report above came
  from the same script in report mode.
- **Disk.** `/project/community` shows 79 GB free of 10 T (account quota 98.9 %). The stage keeps 2 checkpoints
  (about 5.6 GB each) and small result files.
- **Idle GPUs at stage 89's first start.** The start rule scores rs1's and cs3's 60 held-out episodes on the node's
  cores before the trainer starts (finishes on the order of 1,000 at about 6 s over 60 processes: a few minutes).

## 6. Installed (Orchard, 12-14 01:44 EST)

| item | value |
|---|---|
| chain stages | `dopt_sft/stages/89_t4d1_9b.sh` md5 e97925d801d3c3ac6053ecd8e2bbd06c; `90_evalt4d1_9b.sh` md5 3645e0c78231fa3981319dee57d477b1 (87 and 88 keep their dates of 12-13 20:45 and 21:15) |
| code | `dopt_b1_9b/impl_t4d1`, MD5SUMS md5 83822e56 |
| kit | `t4d1_prep/kit`, KIT.md5 md5 ef7d6afe |
| quadprog | 0.1.14 (cp311 manylinux wheel from PyPI, sha256 a0985185...) in `t4d1_prep/site` only |
| pool | `dopt_b1_9b/pool_t4d1`, 3,177 prefixes, sha1 58c8e09b5813 |
| stage files | `t4d1_prep/{eval_t4d1.sh, score_t4d1.sh, write_start_t4d1.sh, merge_start_t4d1.sh, start_rule_t4d1.py, SPEC.env}`, list in `t4d1_prep/MD5SUMS_stage` |
| quotas | repair 5, post 12, sheets 23, bare 24 when rs1's T4 contrast rate is at least .60; written to `t4d1/QUOTAS.json` at stage 89's first start (rs1's log had no update line at 01:44) |

Not as written: the bundle python cannot open a connection to PyPI from the login node ([Errno 16]); the wheel was
downloaded with `envs/verl`'s pip in download-only mode into `t4d1_prep/wheel` (nothing installed into that
environment) and installed from that directory by the bundle python's pip. The first installer run stopped at the
wheel step after copying the code; the second run completed.

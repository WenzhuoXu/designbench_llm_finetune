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

## 7. The start (rs1 step 8): think budget on the held-out episodes; stage 90's pairing; a cs3 restart (read 12-14 07:00)

**Think budget (8,000 tokens) on stage 88's stored held-out episodes, rs1 step 8 against cs3's stored episodes**
(same problems and seeds; `reply.think_end == "budget"`; "before" = decisions taken while the episode has no feasible
design yet; read script `genread/think_heldout.py`):

| held-out T4, 30 episodes each | rs1 step 8 | cs3 |
|---|---|---|
| decisions | 1,256 | 1,226 |
| budget reached, all decisions | .194 (244) | .077 (95) |
| think tokens per decision, mean / median | 4,328 / 4,075 | 2,812 / 2,078 |
| before the first feasible design: decisions | 231 | 177 |
| before: budget reached | .433 (100) | .350 (62) |
| before: think tokens per decision, mean | 6,027 | 5,786 |
| after: decisions | 1,025 | 1,049 |
| after: budget reached | .140 (144) | .031 (33) |
| after: think tokens per decision, mean / median | 3,945 / 3,544 | 2,311 / 1,747 |
| problems with a feasible start (5): budget reached | .172 | .026 |
| problems with a repair start (5): budget reached | .216 | .130 |
| episodes with at least one budget end | 30 of 30 | 17 of 30 |
| decisions refused or malformed (charged, no solve) | .356 (447) | .244 (299) |

The rise sits after the first feasible design (.031 to .140, mean think length 2,311 to 3,945 tokens); before it both
models are long (.350 and .433). Per problem rs1 step 8 is highest on boards 0108 (.52), 0044 (.34) and 0051 (.32).
The other families on the same stored episodes: T1pub .218 against .006 (4,596 against 1,952 tokens per decision),
T3 .238 against .068 (4,475 against 3,043).

**Stage 90's pairing.** The installed `t4d1_prep/eval_t4d1.sh` pairs t4d1's 30 held-out episodes with cs3's stored
episodes only (lines 125-131: `score_t4d1.sh cs3`, `score_t4d1.sh t4d1g<N> ... cs3`, target line t4d1g<N> against cs3).
The reading against rs1 step 8 needs one more scorer call and its copies in that file
(`score_t4d1.sh t4d1g<N> "$X/*.jsonl" rs1g8`; rs1g8's side is already scored: `t4d1_score/t4rev/finn/t4d1/score_rs1g8.json`,
written by the start rule from stage 88's 30 episodes, CPU only). Files that would change: `t4d1_prep/eval_t4d1.sh` and
`t4d1_prep/MD5SUMS_stage` (it lists eval_t4d1.sh's md5 and stage 90 checks it). Both are read by stage 90 only, at its
own start (the md5 check, then `bash eval_t4d1.sh`); stage 89 reads neither (it reads SPEC.env, START.env,
merge_start_t4d1.sh, kit/KIT.md5 and impl_t4d1). So both can be replaced by new files (temp name + mv) at any time
before stage 90 starts. Not changed.

**If t4d1 had to restart from cs3 (procedure, nothing done).** Stage 89 as installed cannot give a cs3 start: with
`t4d1_prep/START.env` present the start rule is not run again, write_start_t4d1.sh refuses to overwrite it, the run
directory's START_USED.sha1 binds t4d1/ to the rs1g8 start, and the rule itself passes for rs1 (+.043). A cs3 start is
therefore a second run beside the first, made of new files only:
1. New files, installed while stage 89 runs (none is read by it): `t4d1_prep/START_cs3.env` (the two cs3 lines
   write_start_t4d1.sh writes: START_NAME=cs3, START_MODEL=.../merged_run3); stage `91_t4d1c_9b.sh` = stage 89 with
   RUN=dopt_b1_9b/t4d1c, ST=START_cs3.env (so no start rule runs) and the same impl, harness, kit, pool, SPEC.env and
   quota formulas; `t4d1_prep/eval_t4d1c.sh` (eval_t4d1.sh with RUN=t4d1c, T4D1_EVAL=t4d1c_eval, arm name t4d1c) with
   its own md5 list; stage `92_evalt4d1c_9b.sh`. The chain lists `stages/*.sh` in order at every stage end, so 91 and
   92 run after 90 without any change to the chain. fin_cache is keyed by problem and design, so the new run can read
   the first run's finishes by pointing DOPT_T4D1_FIN_CACHE at a copy of `t4d1/fin_cache`.
2. What ends stage 89 cleanly: `touch dopt_b1_9b/t4d1/STOP_REQUEST` (a new file; the stage's own stop). The watch reads
   it on its 10-minute tick (rs1: 6 min 18 s after the file was written), stops the trainer at once (the update in progress is not saved),
   writes DONE, and stage 89 ends rc 0 with its `.done` marker.
3. Stage 90 in between: it starts in the same second. With at least one saved checkpoint it measures the stopped
   run's last checkpoint (30 episodes, about 55-80 min on the four GPUs) before 91 starts. To skip it, `touch
   dopt_b1_9b/t4d1_eval/STOP` before step 2 (a new file in a new directory): stage 90 then exits 0 at its first lines
   ("nothing to do") and 91 starts at once. With no saved checkpoint and no STOP file, stage 90 exits 3 and the chain
   writes `90_evalt4d1_9b.failed`; 91 still starts.

## 8. t4d1 runs from cs3: second run t4d1c (coordinator's decision 12-14 07:05)

rs1 step 8 reaches the think budget on .194 of held-out T4 decisions (cs3 .077), above the .15 stop line under which rs1
was stopped, so it is not the start. The rs1-start run (`dopt_b1_9b/t4d1`) was ended by its own stop and stays as it
is; rs1 step 8's held-out reading and adapter stay stored.

**New files only** (built on Orchard from the installed files by exact replacements, `t4d1/cs3_run/up_c/gen_c.py`;
installed 07:05:46 by `install_c.sh`, each by temp name + mv; stages 87-90, eval_t4d1.sh, MD5SUMS_stage, START.env and
SPEC.env unchanged by md5):

| file | md5 | what differs from its original |
|---|---|---|
| `t4d1_prep/START_cs3.env` | 8d64c3db (sha1 5d8e69c1d2ca) | START_NAME=cs3, START_MODEL=dopt_b1_9b/merged_run3 |
| `dopt_sft/stages/91_t4d1c_9b.sh` | d4753174 | stage 89 with RUN=dopt_b1_9b/t4d1c and ST=START_cs3.env; the start-rule block is replaced by a check that the start file exists; a copy of the first run's fin_cache at the first start |
| `t4d1_prep/eval_t4d1c.sh` | cb17c286 | eval_t4d1.sh with RUN=t4d1c, tables in t4d1c_eval, arm t4d1c_qwen35_9b_g<N> (scorer arm t4d1cg<N>), paired with cs3's stored episodes |
| `dopt_sft/stages/92_evalt4d1c_9b.sh` | 8fc07501 | stage 90 on t4d1c / t4d1c_eval with file list MD5SUMS_stage_c |
| `t4d1_prep/MD5SUMS_stage_c` | c2c40cbf | stage 92's list: eval_t4d1c.sh, score_t4d1.sh, merge_start_t4d1.sh, start_rule_t4d1.py, SPEC.env, kit/KIT.md5, START_cs3.env |

Unchanged: impl_t4d1, harness_rs1, kit, pool_t4d1 (sha1 58c8e09b5813), SPEC.env (k = 2), KL .05, the quota formulas.

**Stop and start (chain log, job 185745 on orchard-community-4).**
- 07:06:02 `t4d1_eval/STOP`, then `t4d1/STOP_REQUEST` (new files, temp name + mv; no signal).
- 07:09:33 the watch tick: "stopping phase gpg at step 0"; 07:10:03 DONE; 07:10:24 stage 89 END rc=0. Update 1 of the
  rs1-start run had generated its 256 sessions and was in its training step.
- 07:10:25 stage 90 START and END rc=0 ("t4d1_eval/STOP present: nothing to do"), no measurement.
- 07:10:25 stage 91_t4d1c_9b START; 07:10:29 "start 'cs3' /project/community/wxu2/dopt_b1_9b/merged_run3"; quotas
  repair 5, post 12, sheets 23, bare 24 with fixed/learner [3,2] [6,6] [12,11] [12,12] (`t4d1c/QUOTAS.json` byte-equal
  to the first run's); 07:10:39 trainer phase start: "start = merged SFT merged_run3 (adapters/run3/final 072eadbc1d5d)
  + fresh LoRA r64/a128", pool_t4d1 3,177 prefixes, harness registry T4.
- No `.failed` marker written (the only one in `stages/` is 15_base_train_orchard, 12-03).

**Not as written.** The copy of the first run's finisher cache failed at the first start: the `find -name '*.tmp*'
-delete` in stage 91 also matches the copy's own directory name `fin_cache.tmp`. The stage logged "the run starts with
an empty cache" and went on, as written for that case. Cost: the finishes the first run had cached (353 files) are
computed again when the cs3 run reaches those designs (2.9 s each on Orchard cores); no result depends on it. The block
does not run again (t4d1c/fin_cache exists), and the installed stage file is not touched while the job runs it.

**The stopped rs1-start run's update 1 (256 sessions generated 06:56-07:01; its training step ran to the stop; a
checkpoint `t4d1/ckpt_gpg/global_step_1` was written at the stop, no step line in the log).** Sessions by draw class,
from the session logs and the pool entries' class (read script `genread/t4d1_u1.py`; "first own reply" is the trained
one; invalid = refused or malformed):

| draw class | sessions (starts) | first own reply: budget reached | think tokens, mean / median | invalid | all own replies: n | budget reached | invalid |
|---|---|---|---|---|---|---|---|
| repair | 20 (5) | .100 (2) | 4,174 / 4,199 | .500 (10) | 33 | .121 | .606 |
| post | 48 (12) | .104 (5) | 4,080 / 3,877 | .208 (10) | 101 | .129 | .198 |
| sheets | 92 (23) | .065 (6) | 3,008 / 2,534 | .076 (7) | 189 | .079 | .101 |
| bare | 96 (24) | .021 (2) | 2,675 / 1,964 | .073 (7) | 200 | .050 | .100 |
| all | 256 (64) | .059 (15) | 3,175 / 2,645 | .133 (34) | 523 | .080 (42) | .151 |

Sessions per class equal the quotas x 4. progress.jsonl line of that update: 523 rows, progress .0996.

GPUs of the cs3 run at 07:15:35: 61.0 GB on each of the four (vLLM replicas loaded on merged_run3), host solver lines
ok on orchard-community-4. GPUs without a model from 07:09:33 (stop tick) to about 07:15: 6 min.

## 9. The cs3 run's first updates (t4d1c, read 12-14 07:40; reads only)

At 07:40 two updates are saved (checkpoint 2) and update 3's 256 sessions are generated. No `.failed` marker.

**Phase times** (`t4d1c/phase_times_u1.txt`, step lines of `logs/train_gpg.log`):

| | t4d1c update 1 | t4d1c update 2 | rs1 update 1 | cap1 update 1 |
|---|---|---|---|---|
| generation, s | 257 | 227 | 748 | 523 |
| update_actor, s | 171 | 158 | 869 | 1,066 |
| reference pass (KL), s | 82 | 38 | - | - |
| step, s | 562 | 458 | 1,694 | 1,679 |
| generation, tokens/s | 4,851 (.77 of cap1's 6,315) | | 4,119 | 6,315 |
| training, tokens/s | 13,262 (1.14 of cap1's 11,587) | | 11,183 | 11,587 |

Update 1: 521 rows (256 first replies, of which 168 carry a nonzero advantage and are trained; update 2: 527 / 176),
prompt 11,042 and response 2,391 tokens per row.

**Finisher calls** (`t4d1/fin_*` metrics; cache files): update 1 ran 350 finishes (789 read from the cache, 155 waited
on another worker's finish), update 2 ran 176 (1,202 from the cache); none failed, no group unvalued, no raw fallback;
9 residual cuts. CPU: 970 s in update 1 (16 core-min), 440 s in update 2; per finish median 2.4 s, p90 4.2 s, max
34.6 s, median 47 solves. 638 cache files at 07:39 (597 converged, 40 stopped on the ratio rule, 1 infeasible).
`t4d1c/fallback` holds only the trainer's first-batch file.

**Sessions per draw class** (update 1; quotas x 4): repair 20, post 48, sheets 92, bare 96. Update 2 draws fixed /
learner: bare 12 / 12, post 6 / 6, sheets 12 / 11, repair 3 / 2, as QUOTAS.json.

**Think budget reached and invalid replies, update 1, by draw class** (first own reply = the trained one; the stopped
rs1-start run's update 1 on the same quotas beside it; stop line .15 on the trainer's `dopt/think_end/budget`):

| draw class | sessions | t4d1c: budget reached, first reply | think tokens, mean / median | invalid, first reply | rs1-start run: budget reached | think tokens, mean | invalid |
|---|---|---|---|---|---|---|---|
| repair | 20 | .050 (1) | 2,910 / 2,676 | .500 | .100 | 4,174 | .500 |
| post | 48 | .000 | 2,610 / 2,308 | .271 | .104 | 4,080 | .208 |
| sheets | 92 | .000 | 1,639 / 1,261 | .043 | .065 | 3,008 | .076 |
| bare | 96 | .000 | 1,566 / 1,241 | .104 | .021 | 2,675 | .073 |
| all first replies | 256 | .004 (1) | 1,893 / 1,640 | .145 | .059 | 3,175 | .133 |
| all own replies (the trainer's rows) | 521 | .008 (4) | 1,906 | .136 | .080 (523 rows) | 3,241 | .151 |

Trainer lines: `dopt/think_end/budget` .0077 (update 1), .0133 (update 2); update 3's sessions .014 (7 of 516).
`dopt/invalid_frac` .136, .161.

**The stage's advantage** (`dopt/` and `t4d1/` metrics, updates 1 / 2): groups with signal 33 / 34 of 64 (improve .508
/ .508, repair .6 / .8); T4|improve took its own scale in update 1 (`dopt/adv_self_seeded/T4|improve` .565; 236
improve first rows), S now .696 after three updates; T4|repair S 1.466 to 2.05; ranges improve .565 / .989, repair
1.89 / 3.28; clipped share improve 0 / .025, repair 0 / .15. Mean R0 by class, update 1: bare .024 (positive in .135
of sessions), post .120 (.375), sheets .105 (.380), repair .658 (.5); new classes reached 114 / 110 per update.
KL term 8e-5 / 2e-4 at coefficient .05; gradient norm .015 / .028. Progress line (fixed-pool first replies' return):
.074, .054, .084.

## 10. The continuation of t4d1c from step 18 (stages 96 / 97, installed 12-14 10:30:46)

Coordinator's order 12-14 10:25. Stage 91 stopped at the first decision its progress window allows (18 updates = 4,608
sessions; window means .0566 -> .0746 -> .0811, z .97 and .36). cap1, for which the window of 6 updates was set, ran
512 sessions per update, so its window is 3,072 sessions = 12 updates of this stage.

**New files** (built on Orchard from the installed stage 91 / 92 / `eval_t4d1c.sh` by exact replacements,
`t4d1_prep/up_c2/gen_c2.py`; installed by temp name + mv, `up_c2/install_c2.sh`; copies in `t4d1/cont_run/`):

| file | md5 |
|---|---|
| `dopt_sft/stages/96_t4d1c2_9b.sh` | 2d1eafd8fa0c82392a10eb93fec3b392 |
| `dopt_sft/stages/97_evalt4d1c2_9b.sh` | 51b1a237d0dbf8b65943f32a309139f6 |
| `t4d1_prep/eval_t4d1c2.sh` | 73b3585a77a8d91d2a21aa9918bc6edb |
| `t4d1_prep/MD5SUMS_stage_c2` | 12b311826a3f98dcb21e23f2d399fd0b |

Stages 87-95, `eval_t4d1.sh`, `eval_t4d1c.sh`, `MD5SUMS_stage`, `MD5SUMS_stage_c`, `START.env`, `START_cs3.env`,
`SPEC.env`, `score_t4d1.sh` and `start_rule_t4d1.py` are unchanged by md5; `MD5SUMS_stage_c` still passes. The chain
was in stage 93 (lab27) at the install; 96 runs after 95.

**Stage 96** = stage 91 with three differences:
- same run directory `dopt_b1_9b/t4d1c`: veRL resumes from `ckpt_gpg/global_step_18` (LoRA, Adam state, `data.pt`
  with the sampler), with the run's `adv_scale.json`, `fin_cache`, `QUOTAS.json`, `START_USED.*` and `progress.jsonl`
  as stage 91 left them. The 18 records of `progress.jsonl` are the rule's first 18.
- `DOPT_B1_PR_WINDOW=12`.
- `DONE`: `b1_stage_9b.sh` exits at once on `t4d1c/DONE`. At the continuation's first start, after the stage's own
  checks and the GPU wait, the stage renames it `DONE_step18` and writes `t4d1c/CONT_FROM` (18); from then on `DONE`
  means the continuation has stopped. The first start exits 3 if the last checkpoint is not step 18.

Code, harness, kit, pool (sha1 58c8e09b5813), quotas, k 2, KL .05, the start file check and the STOP_REQUEST path are
stage 91's. Checkpoints go to the same Drive folder (`orchard/project/dopt_b1_9b/t4d1c`).

**Stage 97** = stage 92 with `eval_t4d1c2.sh`, eval directory `dopt_b1_9b/t4d1c2_eval`, file list `MD5SUMS_stage_c2`.
It measures the checkpoint N the continuation stopped at (arm `t4d1c_qwen35_9b_g<N>`, scorer arm `t4d1cg<N>`) on
held-out T4 v4.2 10 x 3 and writes two paired tables, each with the best-class finished, final-incumbent finish and
raw readings and the (a)/(b) split, and each with its target line (`start_rule_t4d1.py`: mean, se over problems, se
over seeds): against cs3's stored episodes, and against t4d1c step 18's stored episodes of stage 92
(`t4d1c_eval/meas/runs/sft/episodes_T4/t4d1c_qwen35_9b_g18`, scorer arm `t4d1cg18`). If the continuation saves no
update beyond step 18 it exits 0 without a measurement.

**Not as the order words it:** the installed progress rule (`impl_t4d1/scripts/progress_rule.py`, unchanged) is a
rolling rule. With window 12 its first decision is at update 36; after that it is read on every 10-minute tick on the
last 36 updates, so a stop can come at update 37, 38, ... and not only at 48. Stage 91 ran the same way (its window-6
rule would have been read at 19, 20, ... had it continued at 18).

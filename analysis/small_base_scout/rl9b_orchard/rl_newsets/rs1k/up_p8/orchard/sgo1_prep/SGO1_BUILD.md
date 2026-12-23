# sgo1 build (Stage 13): how the spec maps onto the code, and the readings taken

Spec: analysis/training_path_20261215/STAGE13_GEMINI_v2.md with the coordinator gate (amendments 1-10), 12-22.
Code: $R9/impl_sgo1 = impl_mfr1 + the files listed below (new files, or copies changed in impl_sgo1 only).

## Parts

| part | file | what it does |
|---|---|---|
| pools | sgo1_prep/build_sgo_pools.py | stored 27B Stream-1 / Stream-2 / s13 trees -> pool_sgo/pool.jsonl (T4, T1pub; train problems) |
| student value | impl_sgo1/dopt_rl/sgo_value.py | R, D of a window with Stream 1's own oracle (beam_collect.oracle, imported read-only) |
| harness | impl_sgo1/dopt_rl/harness_worker.py | op open: the 27B render x_T of the first prompt; op end value "sgo1": sgo_value |
| rollout | impl_sgo1/dopt_rl/agent_loop.py | anchors: one reply per start (session 0 only); sgo1 rows carry x_T and the window value |
| sampler | impl_sgo1/dopt_rl/pool_sgo.py | 4 target cells (fixed / retirable halves), T2pub and T3 anchors |
| teacher | impl_sgo1/dopt_rl/teacher_worker.py | 27B vLLM servers (TP 2 x 2, sleep / wake), prompt log-probs on x_T + y |
| loss | impl_sgo1/dopt_rl/losses_sgo.py | stop log-prob from the fused forward; loss dopt_sgo |
| trainer | impl_sgo1/dopt_rl/trainer_sgo.py | gate, Delta, coefficients, records, stop rules |
| config | impl_sgo1/configs/b1_9b_sgo1.yaml | |
| launcher | impl_sgo1/scripts/sgo_stage_9b.sh | 27B servers + trainer + progress rule + think stop + final Drive copy |
| phase times | impl_sgo1/scripts/phase_times_sgo.py | update 1's phases against the H100 floor (989 TFLOP/s, 3.35 TB/s per GPU) |
| chain stage | sgo1_prep/stage/stage_98x_sgo1_9b.sh, run_98x_sgo1.sh | entry (md5 of the body) and body: md5s, imports under both Pythons, token ids, pool sha1, teacher staging, GPU wait |
| held-out stage | sgo1_prep/stage/98y_evalsgo1_9b.sh, eval_sgo1.sh, readouts_sgo1.sh | 98we form; target T4 finished S_40 vs fcr1g17 (amendment 10) |
| walk / install | sgo1_prep/stage/walk_98x.sh, walk_sgo.py, tok_align_sgo.py, install_sgo1.sh | launch path on CPU; 9B vs 27B prompts token by token; impl / stage / chain installs |

## Readings (spec text vs code / stored data; the reading closest to the gate)

1. Return R and displacement D. Spec 3.3 names the oracles fin_t4d1 hw (T4 improve), fcr1x crossing w(c_feas) q_join
   (repairs) and op1p t1tree.value (T1pub improve): these are exactly beam_collect.oracle, the function that valued the
   stored 27B trees. R_T and every student R_i are taken from that one function, so g and v are ratios of like units:
   - crossing (no feasible design at the start): R = oracle value w(c_feas) q_join (0 when not crossed), D = 0;
   - T4 improve: R = sv - v if sv - v > residual of the best class finish, else 0 (beam_collect._gain's rule);
     sv = the stored start value of the state (stage json), v = oracle value of the window's tree;
     D = -(F(class of end incumbent) - F(class of start incumbent)) when positive and above that class's residual, else 0,
     F = the oracle's class value (min of fin_t4d1 finish and raw costs of the class);
   - T1pub improve: R = max(0, value - O_start), D = min(0, value - O_start) (value = O of the end incumbent when the raw
     incumbent changed, else O_start).
   pkval.session_value (the RL stages' G+, D) uses other utilities (-ln, call weights, L_20); it is not used.
2. Pool states. The stored trees keep oracle values only for whole windows that start at a stage's state. An admitted
   state is therefore the start state of a stored window (stage state_before) with at least one clean branch (first
   decision a 27B solve, not refused or malformed, no forced close, oracle value present) that gained (R > 0) with D = 0.
   R_T = the largest R among those branches (the stored winner when it qualifies; a clean runner-up otherwise). T1pub
   improve branches are cut at H = 4 counted calls (the stored windows ran 6) and valued again by the oracle. States
   inside a window would need window values that were never computed.
3. Collection split (amendment 5, "split evenly between repair and improve"): starts are interleaved over the four cells
   in the order of collection; the stored fcr1 logs give 249 T4|repair starts against 1,457 T4|improve, so the even
   split holds until T4|repair runs out.
4. bypass_mode. The spec's 3.5 assumes bypass mode; amendment 3 asks for log-probs at T 1 without penalties, while the
   RL sampler carries presence penalty 1.5 and top-p .95 / top-k 20. The trainer therefore recomputes the student's
   log-probs (bypass_mode false, as every 9B stage), one optimizer step per update.
5. Teacher pass (amendment 6): the placement that already runs is the vLLM TP 2 x 2 server of the collection. Two 27B
   servers start before the trainer, sleep (level 1) during rollout and update, wake for the teacher pass. Prompt
   log-probs, top 5: p_T^stop = exp(lp of </think>) when it is among the returned entries, else 0;
   log pi_T^cont(y) = log pi_T(y) - log(1 - p_T^stop).
6. Forecast mask. Amendment 1 sets every scored token's weight to 1; impl_cbd1's forecast_spans mask (3.4) still decides
   which tokens are scored (masked sentences are not scored), so no in-head forecast is trained toward the 27B.
7. Student stop probability. The fused LM-head kernel returns only log pi(y). log p_stop = l_stop - l_y + log pi(y), with
   l = h . W from the final hidden state, gives the exact value and gradient; the reference pass returns it the same way.
8. Model failure (3.3): a turn with think_end budget, a malformed or refused reply. budget_any uses think_end == budget
   on any turn of the window. u_i: -0.20 sigma on budget_any, a refused or malformed turn or D < 0; otherwise the
   linear ramp from 0 at 6,400 to -0.20 sigma at 8,000 on the longest think of the window; zero-sum over the siblings.
9. win_clean: R_i >= R_T, D_i = 0, no model failure on any turn, longest think <= 6,400.
10. sigma_OPD: EMA .2 of the RMS of Delta over the scored tokens of rows with g_eff > 0; the first update starts it.
11. Anchors (T2pub, T3): one reply per start (session 0 only), KL-to-anchor term only; no teacher pass, no value.
12. Unvalued windows (sgo_value raised, no model failure): the trajectory does not enter its siblings' baselines (the
    mean of the other valued R); its own g (which does not depend on its own R) and its OPD and KL terms stand; its u
    uses the think ramp only (D taken as 0); the traceback is logged. It never retires its state.
13. Teacher servers run eager (--enforce-eager) with sleep mode level 1 and gpu-memory-utilization .55 (27B weights
    ~27 GB per GPU at TP 2, logits of an 8,192-token chunk, KV); the 9B vLLM keeps its .75 at init while they sleep.
14. adv_version b1 in the config is a placeholder for veRL's estimator switch; the dopt_sgo loss ignores veRL's advantage
    and reads A, B, S and W from the trainer's own put.
15. Stops: the progress rule (W 16, first decision at 48 updates, mode gpg_sgo1, v = (R + D)/R_T on the fixed half) and
    the think stop (think_budget > .15 on two consecutive updates). Either writes STOP_REQUEST; the stage stops the
    trainer, and the result is the last checkpoint before the stop (amendment 9). The last checkpoint is copied to
    Drive by the stage whatever ended the trainer (FINAL_BACKUP.txt), beside the per-checkpoint backup loop.
16. Aborts: run_98x_sgo1.sh writes sgo1/ABORTED and a line in the chain LOG.txt; the held-out stage the same with
    sgo1_eval/ABORTED. No .failed marker is left in stages/.
17. drc collection trees reach Orchard through Drive (drc gbk.sh -> gdrive:dopt_backup/drc/sgo1c -> rclone copy);
    build_sgo_pools.py --path-map rewrites /storage/wxu/sgo1c paths to the Orchard copies.
18. Prompt renders (3.2 item 3; walk tok_align, 32 real states, 4 per cell and half): vocabulary and the ids of
    '</think>' (248069), '<think>\n' (248068, 198) and '<|im_end|>' = EOS (248046) agree. Both renders end in
    '<|im_start|>assistant\n<think>\n' on every state, so no ids are appended to x_T or trimmed from y. The 27B
    template's own render differs earlier: it opens the system turn with its default 38-token line "Reasoning effort
    is set to xhigh. ..." (all 32 states), and in 1 of 32 it keeps one earlier assistant turn's reasoning text that
    the 9B template drops (597 tokens). x_T is the 27B's own render of the same messages; both differences are kept.

## Pool (pool_sgo1, 12-22 19:00; build_sgo_pools.py over cbd1 Stream 1 / Stream 2, sgo1_coll s13 on Orchard, drc s13 snapshot t2)

809 stored windows: 467 states admitted; skipped: no gain 212, family T3 88, no clean branch with R > 0 and D = 0 27,
no clean branch 14, fewer calls left than H 1; no errors.

| cell | states | fixed | retirable | problems | states per problem (min / median / max) |
|---|---|---|---|---|---|
| T4\|improve | 323 | 184 | 139 | 77 | 1 / 4 / 11 |
| T4\|repair | 60 | 40 | 20 | 35 | 1 / 2 / 3 |
| T1pub\|repair | 32 | 17 | 15 | 9 | 2 / 3 / 6 |
| T1pub\|improve | 52 | 29 | 23 | 8 | 2 / 5 / 16 |

Sources: Stream 1 357, Stream 2 6, Orchard s13 94, drc s13 10. Per-problem counts: pool_sgo1/pool_report.json.

## sgo1b (coordinator 12-22 20:35): CPU tail and think rule

Update 1 of sgo1, measured (logs/train_sgo.log step:1, rollouts_sgo/step00001/defer file times): step 3,897 s =
generation 919 + value wait after generation 2,091 + teacher pass 89 + old log-probs 189 + ref 84 + adv 18 +
update_actor 429 + weight sync 23 + checkpoint 16 + first FSDP forward 24 (+ ~15 s other). Values: T4 basin (80) done
19:32, T4 crossing (48) 19:33, T1pub crossing (48) 19:41, T1pub basin (16) 19:44-20:15. The whole wait is the 16
T1pub|improve sessions: O(d_end) (and O(d_s) where not cached) of beam_collect.oracle ran as t1tree's sequential pass
inside the harness process; 31 L_20 searches (lsearch_cache) started for the same sessions were never read by the sgo1
value.

Changes (impl_sgo1b = impl_sgo1 with two files replaced; run dir sgo1b resumes sgo1's newest checkpoint):
- harness_worker.py: `_sgo_t1_prerun` runs O(d_s) and O(d_end) (the oracle's own selection, beam_collect._better_raw) as
  `t1tree.one` processes (txr1d parallel rounds over the free node slots: same accepted path, best design and calls as
  the sequential pass) and waits for their cache files; window_value then reads the cache. Same operator, same cache,
  same R as R_T. `_spawn_t1` starts no L_20 search for sgo1 sessions.
- trainer_sgo.py: progress.jsonl "think_budget" = one rate over all replies of the update (executed target turns +
  anchor replies); target, anchor, per-cell counts beside it ("think_budget_by_cell"). Update 1 by this rule: 61 / 740 =
  .082 (sgo1 logged max(.079, .156) = .156).
- seed_sgo1b.py: copies checkpoint K, tracker, caches, rollout cache (a cached generation of update K+1 is reused by the
  trainer's resume), records <= K with the think rate recomputed.
Stages: 98x3_sgo1b_9b (body sgo1b_s/run_98x_sgo1b.sh, needs sgo1/DONE) and 98y3_evalsgo1b_9b (output sgo1b_eval);
98y2_evalsgo1_9b is held by sgo1_eval/STOP. Walk passed 20:43 (WALK_OK3).

12-22 22:33 (coordinator 22:55): 98x3_sgo1b_9b.sh and 98y3_evalsgo1b_9b.sh held in the chain's stages/ as *.sh.held
(chain_v3 runs only stages/*.sh without .done / .failed; md5s in sgo1_build/MD5_install_sgo1.txt); a method repair comes
on top of sgo1b. seed_sgo1b.py now takes --step N (any saved step: local checkpoint, else the run's Drive copy;
0 = merged_fcr1g17 + fresh LoRA, caches only) and opt-in --reuse-gen / --reuse-teacher for update N+1's cached
generation / teacher pass (off by default: a repair to x_T or the loss may make them stale); the body reads SEED_ARGS
from the stage dir's SEED.env. Dry runs on sgo1 for N = newest (3), 2, 1, 0 resolve; Drive holds global_step_1-3.

## sgo1L: length repair (coordinator 12-22 23:2x; spec analysis/training_path_20261215/STAGE13_LENGTH_GEMINI.md)

Code: `$R9/impl_sgo1L` = impl_sgo1b + `dopt_rl/{harness_worker, trainer_sgo}.py` replaced + `dopt_rl/sgo_len.py` (constants,
PI step, hinge). MD5SUMS f96fa887…; harness_worker c0bbfbce…, trainer_sgo dc972d2c…, sgo_len d79d9e37….
Stage dir `$R9/sgo1L_s` (stage4 817e2150…; SEED.env `SEED_ARGS="--step 0"`), run dir `$R9/sgo1L`, eval `$R9/sgo1L_eval`.
Walk WALK_OK4 22:54:02 (pool 467 states, token ids, stage checks, walk_sgo.py: all passed). Chain entries
`98x3_sgo1L_9b.sh` (ca892dac…) and `98y3_evalsgo1L_9b.sh` (2cb6f46f…) installed 22:55; they sort after the running
98x2_sgo1_9b, and the body aborts unless `$R9/sgo1/DONE` exists. The held sgo1b entries stay `.sh.held`.

Implementation:
- A: `harness_worker._teacher_msgs` renders x_T from a copy of the messages with `sgo_len.TEACHER_SUFFIX` appended to the
  first (system) message after a blank line; S.msgs and the student's prompt are unchanged. The sentence is written into
  every `sgo_records.jsonl` line (`sgo_len.teacher_suffix`).
- B: the ramp `(tmax-6400)/1600` is removed from u_i (ufrac = 1 on budget_any / failed turn / D<0, else 0); g_eff = 0 on
  budget_any unchanged. lambda_k from `sgo_len.lambda_step(I_{k-1}, r_k)` with r_k = the pooled all-reply rate of the
  stop rule, computed in `_balance_batch` after the rollout, before the old-logp pass. The length coefficient
  lambda_k sigma_OPD l~_i / (|G| |T_i|) is added to A_t on T_i (so it acts through log pi, the full policy log-prob, like
  the OPD think term), times N like every other coefficient.
- C: two passes over the teacher-scored tokens: raw Delta first, then b_f per family and the coefficients.
- I_k: `global_step_k/sgo_lambda.json` (written before the weights in `_save_checkpoint`) and the history
  `<run>/sgo_lambda.json`; update k reads I_{k-1} from checkpoint k-1, else from the history, else I_0 = 0 at k = 1; a
  missing I_{k-1} at k > 1 stops the trainer.
- Records (`sgo_records.jsonl` key `sgo_len`, `progress.jsonl` key `sgo_len`): r_k, I_{k-1}, I_k, lambda_k; b_f per family;
  |coefficient| sums of the OPD, u and length terms and their shares; think lengths of j=0 and j>=1 turns per family (n,
  mean, median, budget count); mean raw think Delta by position 0-2k, 2-4k, 4-6.4k per family. Metrics sgo/len_*,
  sgo/b_f/*, sgo/len_share.

Readings where the spec and the code meet (chosen closest to the gate):
1. z_i = the index of `</think>` in the j=0 response (= its think token count); an unclosed think is budget_any, e_i = 1.
2. T_i = every response token up to and including `</think>` (not cut at 6,400 and not limited to the fc-masked scored
   positions): the gate's "think tokens plus </think>".
3. |G_tgt| = the number of target rows of the update (the same G that normalises u_i).
4. b_f is the mean over the scored think tokens of non-bad_0 rows that have a teacher pass (g_eff > 0, teacher ok): rows
   with g_eff = 0 have no Delta. Per family (T4, T1pub), not per cell.
5. sigma_OPD keeps sgo1's EMA (.2) of the RMS; its input is now the Delta actually used (centred think Delta, clamped
   bad_0 / win_clean values), which is the gate's "RMS of the coefficients actually used".
6. Share of the length term: |coef| summed over tokens. Reported twice: over the log pi coefficients (OPD + u + length),
   and with the KL term's coefficient on log pi, W_t |1 - pi_ref/pi| at the old pass, added; the stop-Bernoulli terms are
   not in either.

## sgo1L2: value-wait overlap (coordinator 12-23 00:30)

Readout (sgo1L train_sgo.log step lines, rollouts_sgo/step0000k/defer mtimes, op1p_cache mtimes):
- Update 1 (2,245 s): `txr1/defer_wait_s` 606 s over 192 value files. The whole wait is one T1pub|improve basin
  operator run O(d_end) (T1pub_Qu2017_AZC, spawned 23:49:50 at its window's end, done 23:56:24); every other value was in
  before generation ended. Each session spawned one operator run (O(d_s) was cached), so starting O(d_s) at the window's
  start would not shorten it.
- Update 2 (1,946 s): `txr1/defer_wait_s` 0.5 s; gen 1,383, teacher 100, old-logp 67, ref 61, adv 17, update_actor 274,
  save 12, weight sync 15: the parts add up to 1,929 s (17 s rest). The last value file came with the last session's end
  (00:28:31, a T1pub repair crossing value); generation itself ran to 00:28:31. No value wait in update 2.

Change (`$R9/impl_sgo1L2` = impl_sgo1L with `dopt_rl/trainer_sgo.py` replaced, md5 4768511d…, MD5SUMS fd47f758…): when
value files are still pending, `_sgo_early` runs before `_patch_deferred`: the rollout cache (as handed back; a resume
re-reads the value files, which stay on disk), the balance of the kept rows (j = 0 of every target trajectory + every
anchor reply; the set does not read R), the 27B pass on every j = 0 target row without a budget turn (a superset of
g_eff > 0, since g_eff = 0 on budget_any whatever R is), then the old-logp and reference passes. After the values the
teacher outputs of the g_eff > 0 rows are used (any row not scored early is scored then); the stock old-logp / ref
calls return at once. A failure in the early passes falls back to the stock order. Metrics sgo/early_{cache,teacher,
old,ref,total}_s, sgo/early_used, teacher/rows_scored.

Install at the chain's next start of the stage (job 193954's limit, ~17:19): stage dir `$R9/sgo1L2_s` (stage5 0d7e798e…),
walk WALK_OK5 00:39:47, entry `98x3_sgo1L0_9b.sh` (bc76dcee…) sorts before `98x3_sgo1L_9b.sh` (checked under the
login, C, en_US.UTF-8 and C.UTF-8 collations). It resumes `$R9/sgo1L` from its last checkpoint (rollout cache reused),
never seeds (aborts without sgo1L/SEEDED.json), writes `sgo1L/phase_times_L2.txt` for its first update; when sgo1L ends,
98x3_sgo1L_9b finds sgo1L/DONE and exits. Nothing the running stage reads was changed.

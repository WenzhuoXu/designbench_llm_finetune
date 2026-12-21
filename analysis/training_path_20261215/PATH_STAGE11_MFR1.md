## Stage 11 (mfr1), build of coordinator order 12-21 (spec STAGE11_GEMINI.md sections 3 and 5 with its "Coordinator gate (12-21)")

**Installed.** `impl_mfr1`, the stage body `mfr1_prep/run_98t_mfr1.sh`, the gate `stages/98t_mfr1_9b.sh`, the eval stage
`stages/98u_evalmfr1_9b.sh` and `mfr1/START.env` installed 12-21 ~11:52 by `mfr1_prep/install_mfr1.sh` (temp name + mv,
no CR; md5s in `mfr1_prep/MD5SUMS_mfr1`, `impl_mfr1/MD5SUMS` (79daa9f7...), `mfr1_prep/MD5SUMS_evalmfr1`,
`mfr1_prep/ARCH_SEED.md5`, `mfr1_prep/ANCHOR.md5`). Against `impl_cbr1` only `adv.py`, `agent_loop.py`,
`harness_worker.py`, `pool.py`, `trainer.py` and the new config differ. Chain 191888 (idle since 11:04) picked the
gate up at 11:56:26; GO 11:56; the run started 11:58:36 from step 0 on orchard-community-4 (4 x H100). Held-out
stage `98u_evalmfr1_9b` sorts after it, before `99_evalrs1k_9b` (done).

**Start.** `$R9/merged_fcr1g17` (stage 10's start, sha1s in `merged_fcr1g17.SHA1SUMS`). Fresh LoRA r64 / a128, AdamW
lr 1e-5, KL .05 low_var_kl to merged_fcr1g17, fresh run dir `$R9/mfr1`, fresh `adv_scale.json` (every cell
self-seeded at its first update, gain 1). `mfr1/START.env` = `mfr1_prep/START_mfr1.env` (START_REASON quoted).

**Method as built** (`impl_mfr1` = `impl_cbr1` + the changes below; branch `claude/rs1k-build-f1f32f`,
`analysis/small_base_scout/rl9b_orchard/rl_newsets/rs1k/up_p8/orchard/impl_mfr1`; files changed: `dopt_rl/adv.py`,
`harness_worker.py`, `agent_loop.py`, `pool.py`, `trainer.py`, new `configs/b1_9b_mfr1.yaml`; `losses.py` unchanged):
- **Advantage (`adv.dopt_mfr1_advantages`, `dopt.adv_version: mfr1`), every RL cell.** Per start group, one
  trajectory per sibling (`adv.mfr1_traj`):
  - *model-caused failure* = any executed turn that is not `txr1_valid`: think budget reached, malformed, refused,
    unfinished. Harness_rs1 `Episode._act` charges `refused` only for a reply it rejects (parent does not exist,
    grammar parse fails, `env.apply` rejects the action), the same class as malformed, so it is in the set. A failed
    trajectory stays a member at G+ = 0, D = min(0, D).
  - *infra exclusion* = not valued (`pv` false or G+ missing) or `pk.fin_missing > 0`: the whole trajectory leaves
    the group (A = 0 on its rows).
  - A_ret = the installed `_ret_terms` (Pass@K_c on G+ plus RLOO on D) over the members (>= 2); a group with
    max |A_ret| <= 1e-9 is dropped whole (DAPO dynamic sampling, as fcr1).
  - Scale: x_i = A_ret,i * sigma_ref / sigma_cell, no clip, re-centred over the members; sigma_cell = EMA (beta .2,
    the installed `SCALE_BETA`) of the update's RMS(A_ret) over the cell's active members, updated when the cell
    has >= 12 of them (the installed `SCALE_MIN_ROWS_BRANCH`); sigma_ref = median over the cells' sigma
    (`adv.scale_ref`). The RMS counts each trajectory once.
  - Validity / length term: u_i = sigma_ref * min over the trained turns of `txr1_u / |U_BAD|` (0 to 6,400 think
    tokens, linear to -1 at 8,000, -1 on a failure), centred over all members: A_ij = x_i + (u_i - mean u).
  - Metrics `mfr1/members`, `mfr1/failed_members`, `mfr1/infra_excluded` per cell; `dopt/adv_clipfrac` stays 0.
- **T3|improve (`data.dopt_cell_value: {T3: {improve: mfr1}}`).** cbr1's valuation unchanged
  (`pkval.cbr1_t3_value`, m_cont). `harness_worker._cbr1_step`: the L = 1 stop (j = 0 makes no node, or C(root) =
  C_0) is kept; the stop at the first raw-feasible lineage node of a new class with raw < raw(d_0) is removed, so
  gate-open windows run H = 4. `op_end` records `c_last_G` (last call at which a class was credited G+ > 0) and
  `c_drop` (the call of the end incumbent when D < 0). j_end = the latest of the turns holding those calls and the
  last turn with u < 0; a failed trajectory or one with G+ = 0 and D = 0 trains all its turns. Turns j <= j_end are
  trained at w_row = 1 / (j_end + 1) (PG and KL, `dopt_gpg_fcr1` unchanged); later turns are not trained.
- **Archives (`data.dopt_arch_ucb` and `data.dopt_arch_frontier`: [T3|improve, T1pub|repair]).** Never-drawn keys
  first (n_draw = 0), ordered by descending popcount(sigma), then least recently drawn pid, then at random; a key
  goes back to n_draw = 0 when it is created or strictly improved (`pool._admit_arch1`); once every key was drawn,
  the installed Paprika UCB draw. T1pub|repair `vs|pid|names` keys have popcount 0 (no sigma).
- **Archive warm seed (`mfr1_prep/seed_t3_archive.py` = cbr1's code, run over pkb1, exr1, fcr1 and cbr1 rollouts;
  `DOPT_MFR1_ARCH_SEED`).** 11,282 stored train-split T3 session logs (pkb1 / exr1 / fcr1 / cbr1; held-out problems
  excluded; `b1_learner` decision states only): 23,673 candidates, 0 scan errors, 0 new fin_t3f runs (4,653 stored
  finishes merged first from every run's `fin_cache_t3`, cbr1's included), 374 slots on 50 problems (175 feas,
  199 post; by sigma 100: 21, 010: 72, 001: 37, 110: 64, 101: 26, 011: 86, 111: 68). The run's `fin_cache_t3` starts
  from the merged 4,653 finishes.
- **Replay (E_c, T3|improve and T1pub|repair).** Replay slots draw the record with the highest G+(tau*) among
  problems not yet replayed in the update; ties within 2e-4 (`pkval.CBR1_TOL`, the valuation's criticality step) by
  the lowest mean surprisal of tau* (-log pi_rollout over its response tokens, written as `surp` at admission /
  replacement), then at random.
- **T2pub|anchor.** 4 draws an update from `mfr1_prep/anchor_t2pub/pool.jsonl` (least recently drawn airfoil, one of
  its prefixes uniformly), 8 siblings each, one reply each (`agent_loop`: open, one decide, no step, no simulator
  call). Rows carry `kl_anchor`: A = 0 (PG term 0, KL term only), w_row 1; outside the groups, the zero-contrast
  drop (`_balance_batch` keeps them), the progress value and the think line.
- **Draw** (`mfr1_prep/QUOTAS_mfr1.json`): T3|improve 24 (#feas 17 / #post 7), T1pub|repair 16 (8 fixed / 8
  learner), T3|repair 7, T4|improve 8 (#post 4 / #sheets 2 / #bare 2), T4|repair 5, T2pub|anchor 4; 64 starts.
  K: T3|improve calibrated at update 1 (`mfr1/k_table_mfr1.json`, cbr1's rule), T1pub|repair 1, T4|improve 3,
  T3|repair 1, T4|repair 1.
- **Stop:** mode `gpg_mix1_mfr1`, flat-progress W = 6 (fixed-pool starts only), think line .15 two updates over the
  5 RL cells (anchor rows out), or `mfr1/STOP_REQUEST`.
- **Held-out `98u_evalmfr1_9b`** (98q / 98s form: 40 calls, 3 seeds, T1pub / T4 / T3 / T2pub, `harness_rs1`): own
  target T3 (b) raw S_40 vs fcr1g17 (stage 98q's episodes); every family beside it vs fcr1g17, cbr1g7 (stage 98s's),
  pkb1g18 (stage 98k's) and cs3, (a) / (b), `think_<F>.txt` (held-out think-budget rate per family)
  (`mfr1_prep/REFS_mfr1.env`, `readouts_mfr1.sh`).

**Deviations from the spec, as built.**
1. `pool_t2pub` does not exist as a directory. The anchor starts are every non-learner T2pub entry of
   `$R9/pool_exr1/pool.jsonl` (stage 8's stored T2pub prefixes), log paths made absolute
   (`mfr1_prep/make_anchor_pool.py`): 3,448 entries (3,403 base + 45 initial) on 50 training airfoils (56-75 each),
   calls c0-c3 841 / 896 / 908 / 803, none of the 10 held-out airfoils. The gate's 1,658 is the count of prewarmed
   fixed incumbents (PAGE_rs1k section 22.1), not of the stored prefixes.
2. The anchor draw is its own schedule unit (`"anchor"` in QUOTAS), not a pool cell: it takes no learner state, no
   archive and no replay.
3. Anchor rows have no G+; they are not members of any group, so "kept in vids" does not apply to them.
4. Infra-excluded trajectories get A = 0 on every row (fcr1 still gave them the length term).
5. While no cell has a sigma (only possible before any cell reaches 12 active members), u uses the installed
   amplitude |U_BAD| = 0.1 and x is unscaled.
6. The admission tie-break of E_c (`_exr1_step`, ties within 1e-4 by the lowest surprisal) is exr1's installed rule
   and is unchanged; the gate's 2e-4 applies to the new replay-draw order.
7. sigma_cell is computed over trajectories (one A_ret each); with sum w_row = 1 per trajectory this equals the
   w_row-weighted row RMS of the spec.
8. j_end uses the call indices recorded at `op_end`; a trajectory whose credited call is not found among its turns
   trains all its turns.

**Build check before GO** (CPU, logs in `$R9/mfr1_prep/logs`). `check_mfr1.py`: the pool built from
`b1_9b_mfr1.yaml` with the seed and the anchor starts holds 374 archive entries and draws, for update 1: T3|improve 12
fixed + 12 archive (8 feas, 4 post; frontier-first), T1pub|repair 16, T3|repair 7, T4|improve 8, T4|repair 5,
T2pub anchor 4. `check_anchor.py`: 4 anchor draws opened by `dopt_rl.harness_worker` under the bundle python with the
merged_fcr1g17 tokenizer as `agent_loop` opens them: 4 / 4 open without error or mismatch, think budget 8,000,
prompts 7,253-15,397 tokens.

**First update** (update 1, `impl_mfr1`, 4 x H100; `mfr1/phase_times_mfr1.txt`, step-1 metrics of
`mfr1/logs/train_gpg.log`, `fcr1_prep/gen_profile.py` on `mfr1/rollouts_gpg/step00001`; read 12-21 13:04):

| phase | time | rate | floor / yardstick |
|---|---|---|---|
| rollout (gen) | 1,511 s | 1,479 rows x 3,784 response tokens: 3,704 tok/s (926 per GPU); 1,959 learner requests, prompts mean 23.6 k, 4.63e7 prompt tokens (5.5 x generated) | decode-bandwidth floor at the measured concurrency and context: 0.49 over the span (10 s slices), 0.55 whole-span, 0.60 in the saturated half (cbr1 update 1: 0.53 / 0.54) |
| reference pass (kept rows) | 247 s (adapter-on first forward 10 s) | 13.79 M tokens, 55.9 k tok/s forward | forward ~3 x the training rate or more: at the floor (cbr1 57.8 k) |
| actor update (one optimizer step) | 1,240 s | 459 trained rows, 13.79 M tokens, 11,117 tok/s (2,779 per GPU) | cap1 update 1 11,587 tok/s: 0.96 (cbr1 12,874) |
| weights sync + checkpoint + adv | 28 s | | |
| step | 3,096 s (52 min) | | cbr1 update 1 2,646 s |

No phase is far off its floor or yardstick; nothing changed. The step is 450 s longer than cbr1's update 1: generation
+224 s (full H = 4 on gate-open T3|improve windows, longer replies: 3,784 vs 3,558 tokens mean) and the actor +208 s
(13.79 M vs 13.28 M tokens at a lower rate, 0.96 of cap1). The generation gap to the floor is the one
`PATH_STAGE9_FCR1.md` facts 3-4 attribute (prefill of ~46 M prompt tokens between decode steps, KV-bound running
sequences: mean 45.6 per replica at the measured context, max_num_seqs 64, and the low-concurrency tail).

Update-1 readings:
- K_T3|improve = 4 (p_hat .115 over 96 valid fixed-pool members), frozen in `mfr1/k_table_mfr1.json`.
- sigma_cell (`mfr1/adv_scale.json`, self-seeded): T3|improve .0157, T1pub|repair .218, T3|repair .220,
  T4|improve .481, T4|repair .521; sigma_ref .220 (T3|improve multiplier 14.0).
- Members per cell (failed / infra-excluded): T3|improve 192 (33 / 0), T1pub|repair 128 (52 / 0), T3|repair 56
  (19 / 0), T4|improve 64 (16 / 0), T4|repair 40 (17 / 0). Anchor rows 32 (KL only). E_c records 14.
- Progress (mode gpg_mix1_mfr1) .122 (T1pub .122, T3 .007, T4 .219); think-budget rate .085 (line .15); 171 of
  1,959 learner requests ended at the think budget.

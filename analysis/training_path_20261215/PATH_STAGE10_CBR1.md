## Stage 10 (cbr1), settled 12-21 (build of coordinator order 12-21; spec STAGE10_GEMINI.md sections 3 and 5 with its "Coordinator gate (12-21)")

**Installed.** Gate stage `stages/98r_cbr1_9b.sh` placed 03:08 (chain 191424 was idle; it picked the gate up at 03:08:12
and held its place). `impl_cbr1`, the stage body `cbr1_prep/run_98r_cbr1.sh`, `stages/98s_evalcbr1_9b.sh` and
`cbr1/START.env` installed 03:12 (temp name + mv, no CR; md5s in `cbr1_prep/MD5SUMS_cbr1`, `impl_cbr1/MD5SUMS`,
`cbr1_prep/MD5SUMS_evalcbr1`, `cbr1_prep/ARCH_SEED.md5`); GO 03:12:24; the run started 03:14:33 from step 0 on
orchard-community-4 (4 x H100). Held-out stage `98s_evalcbr1_9b` sorts after it.

**Start.** `$R9/merged_fcr1g17` = `merged_pkb1g18` + `fcr1_eval/adapter_step17` (sha1 67fe0ef47b02...) merged by
`cbr1_prep/merge_fcr1g17.sh` (`merge_sft_adapter.py`, 248 modules; `MERGE.json`, `merged_fcr1g17.SHA1SUMS`). Fresh
LoRA r64 / a128, AdamW lr 1e-5, KL .05 low_var_kl to merged_fcr1g17, fresh run dir `$R9/cbr1`, fresh `adv_scale.json`.

**Method as built** (`impl_cbr1` = `impl_fcr1d` + the changes below; branch `claude/rs1k-build-f1f32f`,
`analysis/small_base_scout/rl9b_orchard/rl_newsets/rs1k/up_p8/orchard/impl_cbr1`; files changed: `dopt_rl/pkval.py`,
`fin_worker.py`, `harness_worker.py`, `pool.py`, `trainer.py`, new `configs/b1_9b_cbr1.yaml`):
- **T3|improve valuation (`pkval.cbr1_t3_value`, cell value `cbr1`).** B(C) = -min(raw_min(C), m_cont(C)) / s_P for
  C_0 (from d_0) and every new class; m_cont = the fin_t3f cache's `end` (the continuous end point before `to_format`),
  valid iff present, finite, no error and no `end_failure` (new field written by `fin_worker`). A start whose d_0 has
  no valid m_cont is refused at open (sampler retires it). A lineage design of a new class without a valid m_cont is
  excluded (counted as `fin_missing`), never valued by raw. Gate C(root) != C_0; G+ credited once per class at its
  first call, w(c) = 0.3 + 0.7 (41 - c) / 40, step > 2e-4; D on an end incumbent in the lineage of a class
  C_end != C_0 valued below B_0 - 2e-4.
- **T3|improve rollouts (`harness_worker._cbr1_step`).** H = 4 decisions; stop at L = 1 if j = 0 makes no node or
  C(root) = C_0, else at the first raw-feasible lineage node with C != C_0 and raw < raw(d_0). Every executed turn is
  trained, w_row = 1 / L_i (`fcr1_all_turns: ["T3|improve"]`, `adv.dopt_fcr1_advantages` unchanged); E_c tau* =
  all its rows (multi-turn replay through `impl_fcr1c`'s fetch).
- **T3 archive (7 regimes).** Key (pid, sigma), sigma = (installed differs from d_0, material differs on a member
  installed in both, offset differs); (0,0,0) excluded; harvested at every in-window decision state with >= 4 calls
  left and an incumbent: `feas` slot = lowest m_cont (raw-feasible current design), `post` slot = lowest V
  (raw-infeasible, no failure, class changed from the parent). Draw: least recently drawn pid, then uniform over its
  regimes within the draw key (#feas / #post).
- **Archive warm seed (CPU, `cbr1_prep/seed_t3_archive.py`).** 9,659 stored train-split T3 session logs of
  pkb1 / exr1 / fcr1 (held-out problems excluded; only `b1_learner` decision states, so operator designs never enter
  prefixes): 20,040 candidates, 0 scan errors, 94 new fin_t3f runs (3,688 stored finishes merged first), 361 slots on
  50 problems (167 feas, 194 post; by sigma 100: 21, 010: 72, 001: 37, 110: 62, 101: 22, 011: 82, 111: 65).
  Loaded by `pool._seed_arch` at step 0 (`DOPT_CBR1_ARCH_SEED`); the run's `fin_cache_t3` starts from the merged
  3,803 stored finishes.
- **T1pub|repair.** K = 1 (RLOO), j = 0 trained only (w_row 1.0), H = 6 ending at the first feasible design; archive
  `vs|pid|names` drawn by UCB (`dopt_arch_ucb`): least recently drawn circuit, then the vs key with the highest
  Paprika learning-potential value plus exploration (unvisited first); E_c (tau* = its j = 0 row): admit when
  G+(tau*) > 0 and the median of G+ is 0; retire when at least half of the fresh siblings cross or the median >= G+(tau*).
- **K_T3|improve** calibrated at update 1 from fixed-pool (initial / base / teacher), non-replay T3|improve members:
  K = clip(round(1 / p_hat - 1), 1, 4), frozen in `cbr1/k_table_cbr1.json` (metrics `cbr1/K_T3i`, `cbr1/K_T3i_p_hat`);
  other K: T1pub|repair 1, T4|improve 3, T3|repair 1, T4|repair 1.
- **Draw** (`cbr1_prep/QUOTAS_cbr1.json`, = QUOTAS_fcr1): T3|improve 24 (#feas 17 / #post 7), T1pub|repair 20,
  T3|repair 7, T4|improve 8 (#post 4 / #sheets 2 / #bare 2), T4|repair 5; T1pub|improve 0, T2pub 0.
- **Stop:** mode `gpg_mix1_cbr1`, flat-progress W = 6 (fixed-pool starts only), think line .15 two updates, or
  `cbr1/STOP_REQUEST`.
- **Held-out `98s_evalcbr1_9b`** (98q form: 40 calls, 3 seeds, four families, `harness_rs1`): own target T3 (b) raw S_40
  vs fcr1g17 (stage 98q's stored episodes, `cbr1_prep/REFS_cbr1.env`); every family beside it vs fcr1g17, pkb1g18
  (stage 98k's episodes) and cs3.

**Build check before GO** (CPU, `cbr1_prep/check_cbr1.py`, logs in `$R9/cbr1_prep/logs`): 40 stored fcr1 T3|improve
windows re-valued under cbr1: 0 errors, G+ > 0 on 9 (fcr1's own value: 10), D < 0 on 1 (fcr1: 2); the early stop
replayed on their decisions ends 27 of 40 at L = 1. The pool built from `b1_9b_cbr1.yaml` with the seed holds 361
archive entries and draws, for update 1: T3|improve 12 fixed + 12 archive (8 feas, 4 post), T1pub|repair 20 (no learner
archive yet), T3|repair 7, T4|improve 8, T4|repair 5.

**Deviations from the spec, as built.**
1. The decision cap in a T3|improve window is H = 4 decisions (`k_dec_max = k`), so L_i <= 4; impl_fcr1d's window
   allowed k + 1 decisions.
2. "Material differs" in sigma compares materials on members installed in both d and d_0 (a member present in only one
   is counted by the topology bit).
3. B_0 uses d_0's own m_cont (the window's raw-feasible designs of C_0 are not pooled into C_0's valuation).
4. The archive harvests every in-window decision state, not only the window's end state; the warm seed likewise uses
   all stored learner decision states.
5. K_T3|improve falls back to 4 only if update 1 has no fixed-pool T3|improve members.
6. `cbr1/START.env`'s last line (START_REASON with parentheses) prints a bash syntax error when sourced, as in exr1 and
   fcr1; START_MODEL and the other lines are set. Left as is: the run's resume check compares its sha1.

**First update** (update 1, `impl_cbr1`, 4 x H100; `cbr1/phase_times_cbr1.txt`, step-1 metrics of
`cbr1/logs/train_gpg.log`, `fcr1_prep/gen_profile.py` on the session logs; read 12-21 04:37):

| phase | time | rate | floor / yardstick |
|---|---|---|---|
| rollout (gen) | 1,287 s | 1,502 rows x 3,558 response tokens: 4,153 tok/s (1,038 per GPU); prompts mean 23.5 k, 33% prefix-cached (7.9 k) | decode-bandwidth floor at the measured concurrency and context: 0.53 over the span, 0.54 in the saturated half (update 2: 0.59 / 0.64; fcr1d update 3: 0.44 / 0.51) |
| reference pass (kept rows) | 230 s (adapter-on first forward 10 s) | 13.28 M tokens, 57.8 k tok/s forward | forward ~3 x the training rate: at the floor |
| actor update (one optimizer step) | 1,032 s | 483 trained rows, 13.28 M tokens, 12,874 tok/s (3,218 per GPU), MFU .20 | cap1 update 1 11,587 tok/s: 1.11 |
| weights sync + checkpoint + adv | 28 s | | |
| step | 2,646 s (44 min) | | fcr1d update 3 2,754 s |

Update 2 ended 43.5 min after update 1 (progress lines 03:42:16 and 04:25:45). Deferred operator wait 1.4 s (512 files,
0 errors). No phase is far off the floor; nothing changed. The generation gap is the one `PATH_STAGE9_FCR1.md` facts 3-4
attribute from the engine metrics: ~42 M prompt tokens per update (5.6 x the generated tokens, 2/3 uncached) prefilled
between decode steps, KV-pool-bound running sequences (mean 45.7 per replica at the measured context, max_num_seqs 64)
and the low-concurrency tail of sequential multi-turn sessions. The prefill volume follows from the prompt form, which
is part of the method; the same vLLM settings run at a higher fraction of the floor than in fcr1d.

Update-1 readings: K_T3|improve = 4 (p_hat .141 over 78 valid fixed-pool members: round(1 / .141 - 1) = 6, clipped
to 4), frozen in `cbr1/k_table_cbr1.json`. Archive cells 431 after update 1 (361 seeded). Progress (mode
gpg_mix1_cbr1) .250 at update 1 (T4 .465, T1pub .170, T3 .055) and .188 at update 2; think-budget rate .094 / .091
(line .15).

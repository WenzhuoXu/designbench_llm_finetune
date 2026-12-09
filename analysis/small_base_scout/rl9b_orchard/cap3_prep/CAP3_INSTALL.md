# cap3 install report (coordinator order 12-09 08:20; installed 08:29 Orchard clock)

Recipe: `analysis/b27_eval_20261207/PLAN_capstage_20261208.md`, "Stage 3 (cap3) as fixed 12-09 08:15". Built as written
except where listed under "Recipe vs code".

## Installed

| item | where (Orchard unless named) | sha1 |
|---|---|---|
| stage file | `dopt_sft/stages/62_cap3_9b.sh` (temp name + mv, 08:29) | `f13719d6c99685e480aad4f92fe8d023165ca6d6` |
| impl | `dopt_b1_9b/impl_cap3` (27 files, `MD5SUMS` sha1 `0f7f28f8993630722f8ea3669fb2eba86336a852`) | |
| changed `dopt_rl/reward.py` | | `c5cc8c9c521b5c6969322bbc28c8c5299bbff8b9` |
| changed `dopt_rl/harness_worker.py` | | `fef1172d6ea118ac6a9817af16668cf49e61a8ca` |
| changed `dopt_rl/pool.py` | | `a8deb25d799869dae5ab131220a2f55c5e92def7` |
| changed `configs/b1_9b.yaml` | | `5ff0676535497c4a9476e76eed8efc575787adc0` |
| changed `configs/agent_loops_9b.yaml` | | `89b308b7b73886f3d2147e702a9375f6b7f89886` |
| new `scripts/build_cap3_seed.sh` (replaces build_cap2_seed.sh) | | `a8b65a8f4bde27c4c73c9e500d3936179d2069a8` |
| new `CAP3.md` (change list) | | `b01573a22a3651aa118221ab6db9f99ad67e8614` |
| unchanged `scripts/b1_stage_9b.sh` | | md5 `78b6d004` (= cap1 / cap2) |
| anchor bank | `dopt_b1_9b/cap3_prep/bank/anchor_bank.jsonl` (read-only, sha1 pinned in 62) | `d9613918218fc5e99036783d08fa726196a1061f` |

Every other impl_cap3 file is byte-identical to impl_cap2 (md5 compared file by file). Stage 62 run by hand at 08:30
passed every pre-check (MD5SUMS, cap3 keys, pool sha1, bank sha1) and stopped with rc 4 at "cap2 has not finished
(cap2/DONE missing)", writing nothing. In the chain it starts after 61 ends rc 0; it seeds `dopt_b1_9b/cap3` from cap2's
`global_step_44` only if cap2/DONE exists and cap2's latest checkpoint is 44. Resume across the job limit: rc 75 at
183329's limit (19:37), successor 183454 resumes 62 from cap3's last checkpoint (`save_freq 1`, Drive copy per checkpoint
by the unchanged ckpt_backup_loop.sh into `gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap3`).

## Per update

- Starts 128: T4 improve 56 (28 `#sheets` + 28 `#bare`, 14 fixed + 14 learner each), T3 anchor 40, T2 improve 16, T1 repair 6,
  T3 repair 4, T4 repair 4, T2 repair 2. Credited responses 128 x 4 = 512 (estimator h, first response only).
- Charged calls at most 56x4x5 + 40x4x5 + 16x4x5 + 16x4x2 = 1,120 + 800 + 320 + 128 = **2,368**.
- Expected minutes per update: **about 21-22**. Basis: cap2 measured 1,106 s per update (gen 628 s, update_actor 379 s) at
  <= 2,176 calls and a 9.1k mean prompt; cap3 has 9% more calls and a 10.7k (bands b0/b1) to 11.7k (band b2) mean start
  prompt on the pool's own prompt_len (cap2's mix: 9.45k by the same count), and solver time is negligible (median solve
  T4 .08 s, T3 .0002 s). 24 updates about 8.5-9 h plus one resume; with cap2's step 44 due about 12:10, cap3 ends about
  21:00-21:30.

## T4 improve halves (pool_r3h_9b, design0 read from each problem's record)

| half | T4 problems in the pool | with improve prefixes | eligible fixed improve prefixes (>= 5 calls left) per bin c0/c1/c2/c3 |
|---|---|---|---|
| 20-sheet design0 | 49 | 49 | 477: 158 / 126 / 120 / 73 |
| bare design0 (0 sheets) | 46 | 38 | 1,226: 165 / 365 / 450 / 246 |

All 46 T4 repair problems are bare. Learner half: cap2's learner pool (256 T4 improve entries at step 32) split by the same
design0 class. Draw simulation from cap2's step-32 sampler state, counter set to 44, 24 updates: 14 F + 14 L per half every
update while learner entries exist, 0 ineligible draws, 0 cross-cell draws.

## T3 anchor bank (CPU, Orchard community nodes: search job 184091, bank + checks 184094 / 184095)

| band | steps | entries | problems | draws over the band (simulated) | draws per start min / median / max |
|---|---|---|---|---|---|
| b0 rho .10-.25 | 45-52 | 82 | 25 | 320 | 1 / 2 / 13 |
| b1 rho .25-.50 | 53-60 | 29 | 8 | 320 | 3 / 8 / 40 |
| b2 rho .50-1.0 | 61-68 (32 slots) | 18 | 6 | 256 | 8 / 9 / 42 |
| native design0 | 61-68 (8 slots) | 12 | 12 | 64 | 5 / 5 / 6 |

Every bank entry is a fresh episode built by the pool build's own `_add_prefixes` (k = 5): the native problem record with
design0 := the reset design, design0_key := its key, reading0 := its solve under the bundle python (re-solve matched the
search's feasibility and mass on all 141), prior_evals := []; native s_P; feasible incumbent at call 0, 40 calls left; prompt
length max 18,409. Problems rotate before a start is reused (problem draw counts differ by at most 1 in every band).

## Re-seeded cell scales

`build_cap3_seed.sh` copies cap2's `adv_scale.json` after update 44 with T4|improve taken out of `reseeded` and `reseed_buf`
(its cap2 record, S carried 0.4213 at step 31 in linear-gain units, re-seeded at step 21, kept under `cap2_T4_improve`).
At update 45 trainer.py's existing re-seed (adv.py `AdvScale.reseed`, before the advantage pass) replaces S for
T4|improve and sets S for the new T3|anchor from **each cell's own j = 0 return ranges of cap3's first update** (224 and
160 first-response rows, minimum 12). Every other cell carries cap2's S (EMA .2); S_ref is the median over cells.

## Recipe vs code

- All cited line numbers match impl_cap2 / harness 55159df / witness_v41 d0684e2: pool.py:352 and :371 (phase asserts),
  trainer.py:339 (re-seed), agent_loops_9b.yaml:13 (call_weight_cells), t3_frame env.py:398 (improve), witness_v41.py:255
  (t3_search).
- T4 halves: "boards whose design0 carries 20 sheets" / "bare-board problems" are read as design0 with 20 / 0 spreader
  sheets (no T4 design0 has 1-19); the counts give the recipe's derived 49 exactly.
- "An unfilled quota falls to the other T4 improve half": a key first falls to its other source (fixed <-> learner), then to
  the other half, then cap2's same-cell fallback, then any cell (counted as cross-cell).
- T3 anchor cell: no fixed / learner split, no UCB, no retirement, no compaction (all 40 slots from the bank); anchor
  sessions' learner ends are never admitted (session `from_prefix` in the bank's ids).
- Resets revert members only (installed / material / radius of the chosen members back to design0's); joint offsets stay
  the anchor's.
- T4 improve reward = C_O x max(0, ln[(C_before + .01) / (C_after + .01)]) on the held incumbent (the floor at 0 matches
  the linear gain's; with a held incumbent the ratio is >= 1).
- Bank reuse in b1 / b2 is high (a b1 problem with one start gives it 5 draws per update); this is what the bank rule
  yields from this search.

## Held-out measurement (drc GPU 4, seeds 0-2)

- Orchard login: `cap3_prep/eval/gcopy_capS.sh` (= cap1's gcopy with STAGE) running for cap2 step 44 and cap3 step 68;
  writes `rl9beval_expected/ckpt_cap44|68.{src,md5}` on Drive after each stage's final checkpoint.
- drc: `wait_eval_capS.sh` running for cap2 (N 44) and cap3 (N 68, starts after cap2's waiter ends); each runs
  `eval_rl9b_capS.sh` (cap1's eval with the stage label, seeds 0-2 in one vLLM session, gpu4.lock, 127.0.0.1), then
  `seed3/run_seed3_capS.sh`: (i) cap1 + cap2 (+ cap3) vs cs3 seeds 0-2, (ii) the stage vs the previous stage, each with
  the readout-D split; the cap1 seeds 1-2 run (eval_cap1_s12.sh) holds GPU 4 until it ends.
- Repo copies: `cap3_prep/drc_eval/` (md5 = drc), `cap3_prep/from_orchard/`.

## cap2 update 1 (global step 21)

Mix as fixed: T2 improve 96, T1 repair 8, T2 repair 2, T3 repair 4, T4 improve 12, T4 repair 6; fixed draw share .875,
cross-cell 0. Advantage share: T2 improve .729, T4 improve .082, T4 repair .066, T3 repair .052, T1 repair .045, T2 repair
.025. Re-seeded at step 21: T1|repair .335, T2|improve .361, T3|repair 1.515, T4|improve .323, T4|repair 1.657 (T2|repair at
step 23); S_ref .348; divisors T2|repair 2.83, T3|repair 4.36, T4|repair 4.77, T2|improve 1.04, others 1; clip fraction
<= .083 (T4 improve). Rows 2,165, trained 476; signal .945 (T2 .99, T3 1.0, T4 .83, T1 .63). Think end: closed .992,
budget .008; invalid .024 (per-cell think / invalid are not logged per cell). Timings: gen 618 s, update_actor 364 s,
step 1,105 s (18.1 min).

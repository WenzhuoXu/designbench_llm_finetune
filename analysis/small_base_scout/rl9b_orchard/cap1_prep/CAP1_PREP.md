# cap1 = capability stage 1 (executable actions + reaching feasibility): prepared 2026-12-08 20:30, NOT installed

Order: coordinator 12-08 20:15. The plan is `analysis/b27_eval_20261207/PLAN_capstage_20261208.md` in the main checkout.
Scope: method and data only.

## What exists on Orchard (`/project/community/wxu2`)

- **`dopt_b1_9b/pool_r3h_9b/`**
  - Fetched from Drive `trace/scratch/dopt/b1/pool_r3h_9b` by temp name + mv.
  - `pool.jsonl` sha1 is `f3c8d4d2…` (= `pool.sha1`); `episodes/` holds 884 files.
- **`dopt_b1_9b/impl_cap1/`** = `impl_r2` with two files replaced (`CAP1.md`, `MD5SUMS`, `md5sum -c` passes):
  - `dopt_rl/pool.py` (md5 `999077201517f58b8d5096cf36f9a214`);
  - `configs/b1_9b.yaml` (md5 `d1e27705caf6110686b8863c49ad19bf`).
  - Every other file is byte-identical to `impl_r2`: trainer.py 326a2421, adv.py 8e341b68, losses.py 7eb47ad1, harness_worker.py b716c2fb, reward.py 4a42cede, agent_loop.py 38e405ab, b1_stage_9b.sh 78b6d004.
- **`dopt_sft/pending/60_cap1_9b.sh`**
  - sha1 `9b059e185ae1d96c5680fec817b8449f4b63ce88`, md5 `64aee21ec5195ccc95d96b445a1fce43`.
  - It is not in `stages/`.
- **`dopt_b1_9b/cap1_prep/`** holds the sources, `cap1_check.py` and its log.

`dopt_b1_9b/cap1/` (the run dir) is not created yet; the stage creates it on its first start.

## The draw (the only change against run2)

| family | starts / update | phases | fixed / learner slots | drawable strata (pool_r3h_9b entries / problems) |
|---|---|---|---|---|
| T1 | 28 | repair only | 14 / 14 | repair c0 308/97, c1 161/20, c2 114/12, c3 84/10 |
| T2 | 18 | repair only | 9 / 9 | repair c0 131/53 (c1 3/1 skipped) |
| T3 | 18 | repair only | 9 / 9 | repair c0 323/146 (c1 9/2 skipped) |
| T4 | 64 | both, as run2 | 16 / 16 cycle twice | repair c0 226/46, c1 30/8; improve c0–c3 323/491/570/480 |

**Repair entries in the pool (all strata):**

| family | repair entries | problems |
|---|---|---|
| T1 | 667 | 97 |
| T2 | 134 | 53 |
| T3 | 332 | 146 |
| T4 | 256 | 46 |

run2 drew from pool_v1_9b instead. pool_r3h_9b adds the add-on problems' initial states. Repair entries: T1 595 → 667, T2 119 → 134, T3 224 → 332, T4 248 → 256.

**T4 mix.**
- run2: T4's repair share within the family was .417 over 40 updates (readout D `start_mix`), i.e. 26.7 + 37.3 of 64.
- cap1 runs run2's 32-slot cycle twice per update, so T4's mechanism is run2's.
- In the fixed-only bound below it draws 21.3 repair + 42.7 improve. In run2, learner T4 picks leaned to repair: 328 learner repair against 296 learner improve over 40 updates.

**Strata skipped (`dopt_skip_strata`).**
- run2's sampler picks the fixed arm (stratum) by UCB, and with T2/T3 restricted to repair only two strata are drawable. UCB then gives each about half of the family's surplus draws.
- Without the skip, the fixed-only bound drew:
  - T2|repair|c1 (3 entries, 1 problem): 216 times in 24 updates, 72 per entry;
  - T3|repair|c1 (9 entries, 2 problems): 24 per entry.
- With c1 skipped, T2 and T3 draw from c0 only.

## Check (`cap1_check.py`, Orchard login node, CPU; log `cap1_check.log`)

1. **Config.** Hydra composes impl_cap1 as the trainer does. The only leaves that differ from impl_r2 are the four new `data.dopt_*` keys. The composed values: mini-batch 384, n 4, lr 1e-5, LoRA 64/128, dopt_gpg, use_kl_loss false, gamma .95, adv_version c, batch 128, k_calls 2, save_freq 1.
2. **Keys absent = run2's draw.** impl_cap1's pool.py and impl_r2's pool.py with run2's data config draw identical prefix-id sequences (512 draws, 4 updates).
3. **cap1 draw, 24 updates, fixed-only upper bound.** Every group reports contrast and no learner state is admitted, so every learner slot hands over to fixed.

   | quantity | T1 repair | T2 repair | T3 repair | T4 repair | T4 improve |
   |---|---|---|---|---|---|
   | starts per update | 28 | 18 | 18 | 20–22 | 42–44 |
   | draws per pool entry (24 updates) | 1.0 | 3.3 (c0) | 1.3 | 2.0 | 0.55 |
   | max draws of one entry | 17 (c1) | 9 | 3 | 35 (c1) | — |

   - With learner states filling their half of the slots, as in run2, the fixed draws halve: T2 ≈ 1.6 per entry.
   - T4|repair|c1 (30 entries, 8 problems) takes about 10.7 starts per update in this bound (8.5 per entry over 24 updates). That is run2's reserve + UCB rule on 64 T4 slots.
4. **Estimator c.**
   - `dopt_b1c_advantages` runs on rows from the five cap1 cells only.
   - `AdvScale.update` leaves T1/T2/T3|improve at their seed S.
   - S_ref = median over the eight cells: .518 at the seed.
   - Advantages are finite.

**Logging.**
- `adv_share` and `adv_range` are written for present cells only; `adv_div` is written for all eight.
- `signal_frac/<family>` and `signal_frac/<phase>` count present groups.
- The progress record averages the strata that have ≥ 4 fixed rows.
- New per-update metric: `dopt_pool/draws/<family>|<phase>`.
- The sampler state round-trips through `state_dict`.

## Length, checkpoints, measurement

- **Progress rule as run2 had it.** `progress_rule.py` uses W = 24 and cannot stop before 3W = 72 updates. run2 ended at step 41 by STOP_REQUEST. The 16-update minimum is inside that. `$R9/cap1/STOP_REQUEST` is honoured, checked every 10 minutes.
- **Checkpoints.** save_freq 1 as run2 (Orchard keeps 2). `ckpt_backup_loop.sh` backs every checkpoint up to `gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap1`, so every 8th update is kept. Resume across the 24 h boundary is run2's: USR1 → rc 75, then veRL `resume_mode` auto with the sampler in `data.pt`.
- **Expected update time.** About run2's 35–41 min. The batch is the same: 128 × 4 sessions, ≤ 2 calls, one optimizer step. Repair windows that reach feasibility end early. This is measured from update 1.
- **Held-out measurement after the stop.** drc GPU 4, as `meas_rl9b_g24` / g40 (j3099 settings: cs3's measurement sampler, think 8,000, k_recent 3, B 40, harness 55159df, the 40 v4 held-out problems, seed 0). Then readout D's before/after-feasibility split against cs3.

## Install, on "go" only

1. Copy `pending/60_cap1_9b.sh` to `stages/60_cap1_9b.sh` by temp name + mv.
2. The chain picks it up within 60 s.
3. If no chain job is alive, submit the chain as usual.

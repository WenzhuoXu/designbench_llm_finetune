# cap1 = capability stage 1 (executable actions + reaching feasibility): installed 2026-12-08 20:36

Orders: coordinator 12-08 20:15 (prepare) and 20:35 (GO, final recipe; Gemini review
`analysis/b27_eval_20261207/gemini_capstage.md` in the main checkout). Scope: method and data only.

## Installed on Orchard (`/project/community/wxu2`)

- `dopt_sft/stages/60_cap1_9b.sh` (= `pending/60_cap1_9b.sh`): sha1 `0d1b167d9e88b4db1879566200c98b9295dc224a`, md5
  `a216f9f2d85d01f006e8bd279823908d`; installed by temp name + mv at 20:36:11.
- `dopt_b1_9b/impl_cap1/` = `impl_r2` with two files replaced (`CAP1.md`, `MD5SUMS`, `md5sum -c` passes):
  - `dopt_rl/pool.py`: sha1 `c3700bb9…`, md5 `022eed0a0de2dfb8b5f616eca0c4d1d5`;
  - `configs/b1_9b.yaml`: sha1 `5b112cfa…`, md5 `a6b8b7677002db4c0607ce8ceae5f8ea`.
  - Every other file is byte-identical to impl_r2: trainer.py 326a2421, adv.py 8e341b68, losses.py 7eb47ad1,
    harness_worker.py b716c2fb, reward.py 4a42cede, agent_loop.py 38e405ab, b1_stage_9b.sh 78b6d004.
- `dopt_b1_9b/pool_r3h_9b/`: fetched from Drive by temp name + mv; `pool.jsonl` sha1 `f3c8d4d2…`; 884 episode files.
- The run dir `dopt_b1_9b/cap1` is created by the stage on its first start.

## Gemini's three code claims, checked against the code

1. **True.**
   - impl_r2 `pool.py` `__getitem__` draws `FAMILIES[item % 4]` with `slot = fam_draws % 32`.
   - `_admit` has no phase filter.
   - `harness_worker.py` `op_end` returns `phase_end = "improve"` once the episode has an incumbent. A repair window ends at the first feasible design (`_next`: `feasible_end`) with `done` False, so that end state would enter the learner pool as an improve entry.
   - The cap1 `pool.py` already restricted every draw path to the family's phase. It now also refuses those entries in `_admit`.
2. **True.**
   - `FIX_PER_STRATUM = 2` (pool.py:83) reserves two starts per target stratum whatever its size (`_draw_fixed`).
   - The fixed UCB then gives a two-arm family about half of its surplus.
   - Measured on the fixed-only bound: T2|repair|c1 (3 entries) and T3|repair|c1 (9 entries) were drawn about 72 and 24 times per entry in 24 updates.
   - cap1 rule (`dopt_fix_min_entries: 20`): a fixed stratum under 20 fixed entries gets no reserve and no fixed UCB draw. Learner entries of the stratum are drawn as usual. Without the UCB part, the reserve-only rule would still give c1 about half of T2's and T3's surplus fixed draws.
3. **True.**
   - `bypass_mode: false` runs the trainer's old-log-prob pass: run2 `timing_s/old_log_prob` mean 301 s, max 414 s, of `timing_s/step` mean 2,268 s (41 updates).
   - `dopt_gpg` is `-log_prob * A` (losses.py). `old_log_prob` enters only its no-grad metrics.
   - `workers/utils/losses.py` (veRL 4f8f090a) passes `rollout_is_weights` only if present, and with `rollout_is: null` it is absent.
   - The v1 `trainer_base.py:1643-1649` bypass branch only copies `rollout_log_probs` into `old_log_probs`. The legacy `apply_bypass_mode`, which switches `loss_mode` to `bypass_mode`, is not on this path.
   - LoRA dropout is 0, so the skipped pass consumed no RNG.
   - Turned on. Loss and update are unchanged.
   - What changes is logging only:
     - `actor/entropy` (computed in the skipped pass) is gone;
     - `actor/ppo_kl` and `clipfrac_mb*` now compare the rollout's presence-penalised log-probs with the trainer's.
   - `calculate_entropy` stays false. The update pass would compute full-vocabulary entropy with gradient at 32k tokens per GPU (memory), and with `entropy_coeff` 0 it would only be a metric.

## Diff against run2 (impl_r2), by file and line

**`configs/b1_9b.yaml`**
- Header, lines 1–15.
- Lines 94–99: `bypass_mode: false → true`.
- Lines 125–128, new under `data`:
  - `dopt_fam_counts: {T1: 34, T2: 8, T3: 18, T4: 68}`
  - `dopt_fam_phase: {T1: repair, T2: repair, T3: repair}`
  - `dopt_fam_fix_lrn: {T1: [17, 17], T2: [4, 4], T3: [9, 9], T4: [17, 17]}`
  - `dopt_fix_min_entries: 20`
- Lines 245–246: `total_training_steps: 100000 → 20`.
- Hydra composition: no other leaf differs.

**`dopt_rl/pool.py`**
- Docstring paragraph (lines 27–47).
- `_schedule`.
- `__init__`: the four keys plus asserts.
- `_index`: fixed count per stratum.
- `_arm_ok`: phase filter, plus the fixed-size rule for fixed draws.
- `_cycle`.
- `_arms` and `_draw_fixed` call `_arm_ok`.
- `__getitem__`: per-family schedule and slot cycle.
- `_admit`: phase filter.
- `observe`, `stats`, `state_dict`: draw counts per family|phase.

**`stages/60_cap1_9b.sh` vs `51_b1_9b_r2.sh`**
- IMPL impl_cap1, RUN cap1, POOL pool_r3h_9b + POOL_DREL.
- Checks: MD5SUMS; pool sha1; the cap1 keys, cap and `use_kl_loss: false`.
- Seeds `adv_scale.json` from `adv_scale_seed_9b_u1.json` on first start.

## Start mix per update (128)

**Checked draw.** `cap1_check.py` (log `cap1_check.log`), 24 updates on pool_r3h_9b, with simulated learner feedback (repair starts reach feasibility with probability .4):

| | T1 repair | T2 repair | T3 repair | T4 repair | T4 improve | T1–T3 improve |
|---|---|---|---|---|---|---|
| starts / update | 34 | 8 | 18 | 22–28 | 40–46 | 0 (none drawn, none admitted) |
| fixed / learner slots | 17 / 17 | 4 / 4 | 9 / 9 | 17 / 17, twice | | |

- T4's phase mix comes from run2's mechanism (reserve, UCB, learner). run2's realised T4 repair share was .417 (≈ 28 of 68); the simulated feedback gives 22–28.
- Fixed-only upper bound (no learner state, every learner slot handed over), draws per pool entry over 24 updates:
  - T1 1.2 (max 21, one c1 entry);
  - T2 1.5 (max 4);
  - T3 1.3 (max 3);
  - T4 repair 2.1 (T4|repair|c1, 30 entries: 9.1 per entry, run2's rule, ≥ 20 entries).
- With keys absent, cap1's pool.py draws the identical sequence to run2's: 512 draws without and 768 with learner feedback.

## Estimator c, logging

- The absent T1/T2/T3|improve cells keep their seed S. S_ref stays the eight-cell median: .518 at the seed.
- `adv_share` / `adv_range`: present cells only.
- `signal_frac`: present groups.
- Progress record: strata present.
- New per-update metric: `dopt_pool/draws/<family>|<phase>`.

## Length

- Hard cap 20 updates (`total_training_steps: 20`). With constant lr and no warm-up, the cap does not change the schedule.
- The progress rule (W 24) cannot stop before 72 updates, so the run ends at 20 unless `$R9/cap1/STOP_REQUEST`.
- Checkpoint every update, as run2, for the resume across the 24 h chain boundary (USR1 → rc 75, resume auto). Orchard keeps 2. Every checkpoint is backed up to `gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap1`, so 8, 16 and 20 are kept.
- Expected time: run2's 35–41 min per update less the 5 min old-log-prob pass, so about 30–36 min. 20 updates ≈ 10–12 h.

## After the stop

One held-out measurement:
- 40 v4 held-out problems, seed 0, the meas_rl9b_g24/g40 harness and settings, on drc GPU 4;
- readout D's before/after-feasibility split against cs3;
- refusals, thinking length and forced closes per family.

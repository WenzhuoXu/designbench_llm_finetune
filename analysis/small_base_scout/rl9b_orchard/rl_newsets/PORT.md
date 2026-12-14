# rl1n — RL stage 1 ("reach feasibility") on the new problem sets: port of cap1's machinery

State 12-13: code, chain stage and install script written; **nothing is installed or started on Orchard**
(only reads: `squeue`, `ls`, `md5sum`, `grep`, downloads). The stage needs the coordinator's specification
before install (section 5).

Names: chain stage `87_rl1n_9b.sh` (84-86 are lab27's), code `dopt_b1_9b/impl_rl1n`, harness
`dopt_b1_9b/harness_rl1n`, pool `dopt_b1_9b/pool_rl1n`, run directory `dopt_b1_9b/rl1n`, settings
`dopt_b1_9b/rl1n_prep/SPEC.env`.

## 1. What the port is

Base = cap1's implementation as it ran (`dopt_b1_9b/impl_cap1`, fetched from Orchard, md5s equal to
`cap1_prep/CAP1_PREP.md`): veRL 4f8f090a, 128 start states × 4 own siblings per update, 2-call window, repair
windows end at the first feasible design, estimator c, `dopt_gpg`, KL 0, fresh LoRA r64/α128, lr 1e-5, one
optimizer step per update, four TP1 vLLM replicas with sleep mode (every GPU generates, then every GPU
trains), `enforce_eager: false`, `save_freq: 1`, `resume_mode: auto`, rollout cache, Drive backup of every
checkpoint.

The only family dependence in the RL code was the family tuple in `pool.py` and the cell names of the scale
seed. Trainer, agent loop, estimator, loss and reward are family-agnostic and unchanged.

| file (`impl_rl1n/`) | vs cap1 |
|---|---|
| `dopt_rl/adv.py`, `agent_loop.py`, `losses.py`, `pairs.py`, `ref_adapter.py`, `reward.py`, `trainer.py`, `__init__.py`, `configs/agent_loops_9b.yaml`, `scripts/ckpt_backup_loop.sh`, `scripts/progress_rule.py` | identical (install compares each with `impl_cap1`) |
| `dopt_rl/pool.py` | family ids from the config key `dopt_families` (absent → cap1's T1..T4 draw, unchanged) |
| `dopt_rl/harness_worker.py` | a repair-origin entry may carry `s_P: null` (its reward never divides by s_P); an improve-origin entry without s_P is an error |
| `scripts/b1_stage_9b.sh` | registry check for the stage's families under the solver-bundle python; `DOPT_AGFEAS` / `AGF_TMP` for the T1pub stack; no 27B seed fallback — a first start without `adv_scale.json` stops; config name by env |
| `configs/b1_9b.yaml` | `dopt_families`; T1pub env vars; four `SPEC-PENDING` lines (counts, phases, fixed/learner slots, length) holding cap1's numbers as placeholders |
| `configs/adv_scale_seed_rl1n.json` | new, placeholder with a `pending` key |
| `scripts/make_pool_rl1n.py` | new: assembles the start-state pool from existing pools (section 3) |
| `scripts/host_solver_check.sh` | new: the collection chains' own per-host design-#0 re-solve lines |
| `scripts/phase_times.py` | new: update-1 phase times beside cap1's |

Harness: `harness_rl1n` is a copy of `lab27/t1c/harness_t1c` (dopt 55159df + `t4_thermal_r2` +
`t2pub_airfoil` + `t1pub_analog`, env.py 994a1c73; registry `T4_thermal -> ThermalEnvR2`, `T2pub`, `T1pub`).
Shipped prompts are that harness's own; the RL path renders through it, so nothing was re-implemented.
T1pub solver stack: `lab27/t1c/stack`, read only.

Stage `87_rl1n_9b.sh`: refuses a config or seed file still carrying `SPEC-PENDING`; checks code, harness,
stack, pool and start-weight checksums; seeds `adv_scale.json` on the first start; exits 75 on the chain's
USR1 after stopping the trainer tree (`usr1_boundary.sh`), so the successor job (185745) resumes from the
last checkpoint; writes `rl1n/phase_times_u1.txt` after update 1.

## 2. The coded held violation V on an unmeasurable or NaN T1pub reading

`dopt_rl/reward.py` (md5 4a42cede, unchanged since cap1):

```
44  M_CAP = 1.0e3
49  def design_violation(result, n_constraints):
52      cons = list(getattr(result, "constraints", None) or [])
53      if not cons:
54          return 0.0 if result.feasible else n_constraints * math.log1p(M_CAP)
56      for c in cons:
57          x = -float(c.margin)
58          x = M_CAP if not math.isfinite(x) else min(max(0.0, x), M_CAP)
59          v += math.log1p(x)
69  def held_state(ep):
71      inc = ep.incumbent()
72      if inc is not None: return HeldState(True, float(inc.result.objective))
75      return HeldState(False, min(design_violation(n.result, n_c) for n in ep.nodes))
```

- **Unmeasurable reading (prompt shows `margin -1000000.0000`)**: x = 1e6 is capped at 1e3 →
  log1p(1000) = **6.9088 per constraint**.
- **NaN margin**: line 58's `not math.isfinite` → the same cap → **6.9088**. A NaN margin cannot arrive from
  T1pub: `t1pub_analog/env.py` `_solve` (lines 217-221) turns a NaN metric into None, and
  `dopt/families/common.py` `constraint()` (lines 29-31) and `dopt/env.py` `ConstraintValue.make` (lines
  165-166) both write margin −1e6 for a missing or non-finite value.
- **Result with no constraints, infeasible** (failed solve): 11 × 6.9088 = **76.0** (line 54).
- T1pub has 11 limits; PM is two of them (PM_min, PM_max on one metric), so an unmeasurable PM costs
  2 × 6.9088 = 13.82. All 11 unmeasurable: V = 76.0.
- Held V = the minimum of V over all designs the episode holds, supplied ones included (line 75).

What this pays (`call_reward`, lines 106-120, C_P = C_F = .5): `.5 × (V_before − V_after)` while infeasible,
`.5 × V_before + .5` on first feasibility. One constraint going from unmeasurable to measurable-but-violated
by margin m pays `.5 × (6.9088 − log1p(|m|))`, up to 3.45; the same constraint going from margin −1 to met
pays .35. A T1pub design that meets all limits but has no objective is infeasible with V = 0 (pays nothing
further until an objective exists). Train design #0 of `Alfio_RAFFC` has no objective and violates 9 of 11.

## 3. Start-state pools (train problems only, no new episodes)

`make_pool_rl1n.py` keeps an entry only when its problem is a split-`train` record of the family's train file
and its episode-log header names the same problem; s_P is recomputed with `reward.objective_scale` /
`family_units` (never a witness); episode logs are hard-linked.

| family | source pool (Orchard) | train file | entries by stratum (calls c0..c3) |
|---|---|---|---|
| T1pub | `lab27/t1c/pool2` (706 prefixes, 9 circuits) | `lab27/t1c/data/train.jsonl` md5 09e6aa46 ✓ | repair 171/138/111/92 = 512; improve 5/43/72/74 = 194 |
| T4 v4.2 | `lab27/r5work/pool` (8,049 with T2pub) | `lab27/r5/data/T4_v42_train_prelim.jsonl` md5 1e240211 (50 problems; 0008 replaced by 0012 in this file) | repair 303/33/10/9 = 355; improve 3,823 |
| T2pub | `lab27/r5work/pool` | `lab27/r5/data/T2pub_v1_train.jsonl` md5 8357afcf (50) | repair **7** (all c0); improve 3,864 |
| T3 (v4, as cap1) | `pool_r3h_9b` (sha1 f3c8d4d2) | `dopt/data/families/v4/T3/train.jsonl` | as cap1 |

Facts that bear on the specification:
- **T2pub has 7 infeasible-incumbent prefixes**, under the 20-entry minimum for a fixed stratum
  (`dopt_fix_min_entries`). It cannot supply repair starts as cap1's recipe draws them.
- **T4 v4.2 repair**: 355 entries; strata c2 (10) and c3 (9) are under 20 → no fixed reserve there.
- **T1pub s_P**: lab27's pool2 stored |better − ordinary| of the private witnesses. The port replaces it with
  `objective_scale` (|objective of design #0|); `Alfio_RAFFC` has no objective → s_P null, usable for repair
  starts only. Every T1pub train design #0 is infeasible, so T1pub has no family unit.
- The T2pub pool was built on the pre-label train file (8357afcf); the labelled final file (55508fbc in the
  record) was not compared here.
- Pool sources sit under `/project/community` (100 % used, 88 G free at the read, periodically wiped).

## 4. Time for one update

cap1 measured (20 updates, 128 × 4, 985 rows in update 1, 12,182 prompt + 3,353 response tokens per row):

| phase | update 1 | mean |
|---|---|---|
| generation | 523 s | 455 s |
| update_actor | 1,066 s | 908 s |
| update_weights | 21 s | 19 s |
| save_checkpoint | 15 s | 15 s |
| step | 1,679 s | 1,421 s (23.7 min) |

Rates: generation 6,315 tok/s (1,579 per GPU), training 11,587 tok/s (2,897 per GPU). `phase_times.py`
prints the new stage's update 1 against these.

Expected for rl1n (not measured): **24-35 min per update**. The new sets change generation only, through
T1pub solves (28.5 CPU-s median, longest 250 s; prompts median 12,452 tokens, close to cap1's): N T1pub
starts × 4 siblings × 2 calls. 34 starts → 272 solves ≈ 7,750 CPU-s, 2-3 min of wall over the 48 harness
workers; 128 starts → 1,024 solves, 7-10 min. Training time follows the row count as in cap1.
From the stage's start at 02:00 to the job boundary at 06:52 that is 8-12 updates; the stage then resumes in 185745.

## 5. Open — set by the specification

1. **Families and starts per update** (sum 128): `dopt_fam_counts`, `dopt_fam_phase`, `dopt_fam_fix_lrn`.
   T2pub as repair starts is not drawable (7 entries); whether T3 is in; whether feasible-incumbent starts
   of T4 / T2pub / T1pub enter (they need a reward unit: cap1 paid linear gain / s_P).
2. **Reward on T1pub**: as coded (section 2) or another rule for the unmeasurable sentinel.
3. **Start model**: cs3 = `merged_run3` is on Orchard, checksummed, ready. Another start is an adapter path +
   sha1 in `SPEC.env`; the stage merges it on the node (~5 min per new node).
4. **Scale seed for the new cells** (`adv_scale_seed_rl1n.json`): no RL update has run on T1pub, T2pub or
   v4.2 T4, and cap1's trainer needs a seed file. A cell absent from the seed gets divisor 1 and the clip
   ±S_ref in update 1 and its own range from update 2.
5. **Length** (`total_training_steps`): cap1 had a hard cap of 20.

## 6. Install (after the specification, not before)

1. Fill the `SPEC-PENDING` lines of `impl_rl1n/configs/b1_9b.yaml`, the seed file (drop `pending`), and
   `SPEC.env` from `SPEC.env.template`; regenerate `impl_rl1n/MD5SUMS` on LF content
   (`cd impl_rl1n && find dopt_rl configs scripts -type f | sort | xargs md5sum > MD5SUMS`); commit.
2. Upload `rl_newsets/` to `dopt_b1_9b/rl1n_prep/up`; `bash install_rl1n.sh` on the login node (copies, md5s
   and one pass over the pool lines; strips CR first). It creates new names only and installs the chain stage
   last, by temp name + mv. Nothing a running stage reads is written.
3. The chain picks up stage 87 after 86. After update 1: `rl1n/phase_times_u1.txt`.

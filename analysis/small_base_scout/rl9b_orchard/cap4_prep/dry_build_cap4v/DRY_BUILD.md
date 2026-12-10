# Stage 64 cap4v, 6-call amendment: dry build (2026-12-10 00:06-00:16)

The amendment is the coordinator's 12-10 build order (roundtable 20261209-233522-18c0, `analysis/b27_eval_20261207/AMEND_cap4v_6call_20261210.md`).

What changed in `impl_cap4v`:
- `agent_loops_9b_cap4v.yaml`: `k_calls` 6, giving 6 charged calls and at most 7 decisions in every cell.
- `b1_9b_cap4v.yaml`: rollout `n` 4, `gae_lambda` 1.0, `ppo_mini_batch_size` 448.
- `harness_worker.py`: a learner end becomes a learner prefix at `B - calls >= 2`.
- `adv.py` / `trainer.py`: in cells with alpha_F = 0, a lone sibling's physical contrast is 0. Its validity credit is kept.
- `prover_hook.py` / `prover.py`: START.json carries `cells`, the cells with alpha_mu > 0. The runner reads phase0 from the log header; `agent_loop.py` now writes phase0 into the actor meta. A log without phase0 is deferred until `expected.jsonl` names it. `expected.jsonl` lists only the selected sessions.
- `64_cap4v_9b.sh`: launcher literals and header updated.

Run: `run_dry3.sbatch`, as an overlapping step (32 CPUs) in prover job 184445, on a node shared with prover workers. Inputs are cap2 step 44 as before. The prover report is `prover_report_partial_2223.json`, with alpha_mu > 0 in T1|improve (.919) and T4|improve (.306) only. Results are in `results3/`.

| part | result |
|---|---|
| draw | 64 starts, 16 per family, fixed 32 / learner 32. Improve starts T1-T4: 4 / 12 / 7 / 8. |
| seed | `build_cap4v_seed.sh` from cap2 step 44: SEED.md5 (31 files) check passes; adv_scale.json absent. |
| alignment | 512 of 512 sessions aligned; 0 without V; 0 mismatches. |
| estimator g | lambda 1, update 1 self-seeds. 2,109 of 2,173 rows have a nonzero advantage. |
| prover | START.json cells [T1\|improve, T4\|improve]. 48 of 512 sessions selected, 384 of 384 units done. Wait 132 s (8 + 8 processes, shared node), no cap hit. 48 sessions valued, 48 with a term. The stored cap2 logs have no phase0, so they waited for `expected.jsonl`. |
| extract / score | 4.8 s / 0.6 s |
| refresh | 243 s, in the background (shared node) |

Units per update with this draw:
- T1|improve: 16 sessions × 4 seeds = 64 units.
- T4|improve: 32 sessions × 8 seeds = 256 units.

They are served by 32 + 32 trainer-node processes and the companions.

Time per update: about 44-58 min.
- Generation (about 21 min) and optimizer (15-18 min) are the amendment's derivation from cap3's recorded rates; they are not measured here.
- Measured here: prover wait at most about 2 min, extract plus score under 10 s. Refresh runs in the background.

Previous installed version (2 calls, n 8, lambda .5): kept on Orchard as `$R9/impl_cap4v.v20261209_2call`.

# Stage 64 cap4v: dry build against cap2 update 44 (2026-12-09)

The run used the installed tree `$R9/cap4_prep/impl_cap4v` (MD5SUMS beside it) and config `b1_9b_cap4v.yaml`.
The inputs were cap2 `ckpt_gpg/global_step_44` and `rollout_cache/gpg_step44.pt` + `rollouts_gpg/step00044`.
There were two runs:

- **Run 1**: job 184509, its own 32-core preempt node (orchard-community-1). It ran `run_dry.sbatch`: draw, seed, credit. Results are in `results1/`.
- **Run 2**: the credit part again, after the prover claim change below. It ran as overlapping steps in prover jobs 184418 / 184434 (`dry_parts2.sh` C / D). One companion server ran beside the trainer-node servers. Results are in `results2/`.

## Results

| part | result |
|---|---|
| draw | 64 starts: 16 per family, fixed 32 / learner 32, one fixed start per eligible stratum (`results1/draw.md`). |
| seed | `build_cap4v_seed.sh` from cap2 step 44: checkpoint md5 = original, progress.jsonl cut at 44, adv_scale.json absent. Archive is ext_v4's (it already holds cap2 up to 44). SEED.md5 check passes. |
| alignment | 512 of 512 sessions aligned with the extractor's records (decision indices, phases, finite V); 0 without V, 0 mismatches. |
| estimator g | Update 1 self-seeds (`dopt/adv_self_seeded` 1). 2,129 of 2,173 rows carry a nonzero advantage. Per-cell ranges, clip fractions and shares are in `results1/credit.json`. |
| prover (run 1) | 16 processes on the trainer node only, no companion: 718 of 3,968 units in the 300 s cap; 66 sessions valued. |
| prover (run 2) | Three servers shared the units (generation 144, companion 598, tail 246 done); claims = units done + units in flight. CLOSED stopped every server at the cap; the companion exited on `<run>/DONE`. 124 sessions valued, 74 with a term (uids with two or more valued sessions). |
| V_F refresh | Eight instances refreshed, 200 steps each, on CPU with 16 threads: 123 s on its own node (run 1), 199 s on a loaded node (run 2). It runs in the background during the next generation. |

## Fixes the dry build led to (in the tree above)

- `dopt_vm/prover.py`: a server claims a unit only when one of its processes is free, so units spread over the trainer node and the companions. Before, the first server claimed every unit at once and the companions got none. Takeover is by heartbeat: `alive/<host>_<pid>`, older than 60 s.
- `dopt_rl/trainer.py`: `vf/extract_s` is the extractor's own wall time; `vf/prepare_wait_s` is the wait after generation (extractor and prover side by side).
- `dopt_vm/model.py`: the refresh's autocast is on only on CUDA (CPU refresh, no warning).

## Time per update

| part | time |
|---|---|
| generation + training | as cap3: 35-41 min |
| prover wait after generation | 99 s mean / 140 s max in the tail simulation with measured runner cost and two companions (three are kept queued or running); 300 s cap |
| extractor | 3-5 s (512 logs) |
| V_F scoring | ~1 s |
| refresh | 2-3.5 min in the background during the next generation |

Expected: **37-44 min per update**, and 40-46 min in an update that hits the 300 s cap.

T1 seeds × calls is **4 × 20**: 60,600 CPU-s per update. The 4 × 10 option (37,187 CPU-s) is not needed to fit the cap with the companions.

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

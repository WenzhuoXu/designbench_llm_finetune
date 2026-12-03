# toy_run1: comparators on the toy truss family (2026-12-02)

**Setup.** 24 problems from `dopt/families/toy_truss2d_gen.py` (12 repair starts, infeasible; 12 headroom starts, feasible). B = 40, 3 seeds, 7 comparators: 504 episodes.

- Job: trace `biosimmlab` partition, 16 CPUs, slurm 774344, 17 min.
- Logs: Google Drive `gdrive:dopt_backup/trace/scratch/dopt/runs/harness/toy_run1/episodes/` (md5-checked; cluster copy cleared 12-02; restore: `~/bin/rclone copy gdrive:dopt_backup/trace/scratch/dopt/runs/harness/toy_run1 DEST -l`) (143 MB). This folder holds `problems.jsonl`, `summary.json`, `verify.json` and `s_curves.png`.

**Replay.** 504 of 504 episodes replay-verified. The check covered each log's problem against `problems.jsonl`, the supplied designs re-solved live, and every call re-solved live. Ledger and score matched in all of them.

| method | S_20 | S_B | feasible @20 | feasible @B | wall s / episode |
|---|---|---|---|---|---|
| turbo (SCBO, reference) | 0.257 | 0.292 | 0.528 | 0.667 | 157.7 |
| greedy | 0.270 | 0.280 | 0.556 | 0.583 | 0.04 |
| evo (μ+λ) | 0.252 | 0.264 | 0.514 | 0.556 | 0.06 |
| cmaes (reference) | 0.254 | 0.259 | 0.514 | 0.528 | 0.46 |
| phi_select | 0.250 | 0.253 | 0.500 | 0.514 | 0.06 |
| nsga2 (reference) | 0.250 | 0.250 | 0.500 | 0.500 | — |
| uniform | 0.250 | 0.250 | 0.500 | 0.500 | 0.06 |

**Reading.**
- The headroom starts sit at q = 0.5 from call 0, because they are feasible but heavier than the ordinary witness. Every gain above 0.25 comes from repairing infeasible starts.
- Only greedy, on one problem, got below the ordinary witness: S_B 0.504 there.
- Within 40 calls, none of these comparators reaches the ordinary-to-better band on this family. The fractional part of q is therefore not exercised by these baselines.

**Ledger totals over 72 episodes per method:**

| method | solve | divergence (mechanism) | revisit (free) |
|---|---|---|---|
| uniform | 2570 | 310 | 17 |
| greedy | 2553 | 327 | 9 |
| phi_select | 2537 | 343 | 18 |
| evo | 2375 | 505 | 36 |
| cmaes | 2880 | — | — |
| turbo | 2880 | — | — |
| nsga2 | 2880 | — | 715 |

For nsga2, the free revisits are decoded duplicates.

# lab27 step 4 on T4 v4.2 held-out (rev2), drc j3540, 12-13 05:10-06:54

Setup:
- Adapter: lab27/step4/work/run/final, sha1 28206962e467 (r 64, alpha 32), from Drive lab27s4/keep/final. Served as
  LoRA "lab27s4" on base Qwen3.5-9B @ c2022362.
- Same as cs3 j3522: harness t4r2/repo, problems heldout_prelim.jsonl (sha256 fdf61540c575fca4), seeds 0-2, B 40, and
  the measurement settings. The measurement copy differs from cs3's in 5 lines: M, ADAPTER, served name, method, actor.
- The solver check was exact.
- Replay (verify_tally, every call re-solved): 30/30 episodes, and the only finding is "finished episode without a
  score". The cli's own verify lists at most 20 failures (cli.py `bad[:20]`).

| quantity | step 4 | cs3 (j3522) |
|---|---|---|
| valid share, pooled | 1,105/1,255 = 0.880 (refused 148, malformed 2) | 974/1,228 = 0.793 (refused 250, malformed 4) |
| first feasible call | 30/30 reach one; 20 by call 4 (call 1: 2, call 2: 14, call 3: 3, call 4: 1); others at 5-16, and 23 (T4_board_0044 s0, 19 refusals) | 30/30; 21 by call 4; one at 34 |
| feasible designs of 40 | 7-28, mean 18.8 | 3-25, mean 15.5 |
| best / design0, 15 headroom episodes | 0.001-0.301, median 0.157 | 0.067-0.409, median 0.138 |
| best / ordinary | below 1 in 30/30; 0.0005-0.349, median 0.036 | below 1 in 30/30; 0.001-0.437, median 0.122 |

Paired differences, step 4 minus cs3, over the same (problem, seed). Mean, with se over pairs:

| quantity | all (30) | repair starts (15) | headroom starts (15) |
|---|---|---|---|
| valid share | +0.086 (0.028) | +0.094 (0.048) | +0.078 (0.032) |
| first feasible call | -0.33 (1.22) | +0.13 (2.38) | -0.80 (0.66) |
| feasible designs of 40 | +3.30 (0.98) | +3.93 (1.58) | +2.67 (1.21) |
| best / design0 | -0.044 (0.031), n 15 | - | -0.044 (0.031) |
| best / ordinary | -0.042 (0.023) | -0.034 (0.033) | -0.050 (0.034) |
| step-4 best cheaper than cs3's | 19/30 | 11/15 | 8/15 |

Both arms reach a feasible design in all 30 pairs. The S_B table, with its before/after-feasibility split, waits for
`better` in the problem file.

Files on drc (Drive copy gdrive:dopt_backup/drc/home/dopt_9b/t4r2):
- t4r2/meas_s4/readout_t4r2.{md,json}: per problem and seed.
- t4r2/meas_s4/pair_s4_cs3.md: the paired table.
- t4r2/meas_s4/verify_tally_T4.json.

# SLIC evaluator and T4 generator: what exists (read 2026-12-24)

## SLIC
A runnable evaluator exists on Orchard. `W/dopt/solvers/env.sh:6` sets `DOPT_SLIC_BIN` and `SLIC_REPO`; the worker is
`harness_rs1/dopt/families/t1_analog/slic_worker.py` (ngspice-41, released slic-agent and slic-data, 65 nm model card).
- Training file `data/standard/train.parquet`: 6,442 tasks on 34 circuit topologies; starts 4,544 valid / 1,898 invalid;
  goals easy 1,566, medium 1,667, hard 1,613, frontier 1,596.
- Three stored start states (rows 0, 3000, 6000; three topologies) went through the worker on 12-24: gain, power, bandwidth and
  phase margin equal the stored values. The other 31 topologies were not run on Orchard.
- Seconds per call: 0.47 (first call), 0.03 and 0.10 in that run; stored note 0.06-0.3 (`scripts/fill_t1_records.py:58`).
- trace holds a second copy (`dopt_bench/{envs/slic,repo/slic-agent,data/slic}`); its 12-02 log has one episode equal to the stored
  values to 8 digits. It was not run today.
- Script: `slic1.py`.

## T4 generator
Index is the only input: zone (0-3) and component count (4-7) are drawn from the index's seed (`t4_thermal/env.py:746-760, 776`),
so a group cannot be requested and there is no upper index. Indices 0-119 were requested. 118 have a stored board; 117 and 118 have none.

| group | in the current pool (88) | stored, train side, not in the pool |
|---|---|---|
| zone0/n4 | 8 | 0008 |
| zone0/n6 | 7 | - |
| zone1/n4 | 3 | - |
| zone1/n5 | 14 | 0087 |
| zone1/n6 | 9 | 0040, 0048, 0114 |
| zone2/n4 | 8 | - |
| zone2/n5 | 8 | - |
| zone2/n6 | 7 | 0001 |
| zone2/n7 | 6 | 0070 |
| zone3/n4 | 3 | - |
| zone3/n5 | 3 | - |
| zone3/n6 | 12 | - |

Held-out groups (excluded): zone0/n5, zone0/n7, zone1/n7, zone3/n7.
- Six of the seven stored boards are excluded by the rule below. 0114 (repair) was generated after the 116-board snapshot and has no
  reading on the current solver, so the stored supply is at most one board.
- New indices from 120 on: 0-119 gave 95 train-side boards; 88 of the 94 read on the current solver were admitted. At that rate
  another 120 indices give about 88 boards, spread over the groups about as in the table (arithmetic, not generated).
- Generation seconds a board (`generation_seconds`, 118 boards): median 240, mean 241, range 83-551. `families/REPORT.md:49` has
  29 s for the 20 boards of the earlier set.
- The generator runs on the old solver only: `t4_thermal_r2/env.py:262-264` raises. New boards need the re-reading on the current
  solver (`t4r2/r2_check.py`) and the record rebuild (`build_t4new.py`, whose board list is written in the file).

Membership rule of the growth from 50 to 88:
- Conditions: `stdeval_eval_20261210/t4r2/r2_assemble.py:33-49` (`why_not`): start without hardware infeasible; the generator's
  no-hardware layout search misses a limit; a uniform sheet within the mass budget is feasible (`ordinary`); a repair start is
  infeasible, a headroom start feasible; no stored design without hardware is feasible.
- Admission: `training_path_20261215/STAGE6_GEMINI.md:40`: the 44 unused train-group boards minus 0001 (no `ordinary`), 0008
  (feasible without hardware), 0087 and 0040 (no-hardware search within 1.67 K and 4.10 K of the limit) = 40. Same text in
  `up_p7/orchard/prep/code/build_t4new.py:6-9`; readings in `T4D1_ITEMS_20261214.md:140-163`.
- 0048 (0.70 K) and 0070 (3.06 K) left the 50: `impl_pkb1/scripts/make_pool_pkb1.py:23`. 50 - 2 + 40 = 88.
- The margin rule has no written number: the four excluded boards miss by 0.70 to 4.10 K, the closest admitted one (0011) by 5.14 K.

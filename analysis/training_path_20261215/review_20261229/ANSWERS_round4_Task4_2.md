# Review 12-29, round 4, Task 4.2: what the T4 episodes spend their calls on (stored held-out episodes)

Source: stored held-out T4 episodes on drc, seeds 0-2. Every number below is a deterministic count from those files and nothing else; there is no new generation.
- Lines and boards: fcr1g17, base27b, teacher, cs4 on boards 0108, 0051, 0031, 0024, 0044, 0018 = 72 episode files, every one with a footer that does not carry `failed`.
- Finisher files: 54, one per episode for fcr1g17, base27b and teacher, in `done_c2/fin/T4/<board>/`. cs4 has no stored finish, so its finished q_40 is "not stored".
- Record file: `done_c2/data/T4.jsonl`.
- Script: `analysis/done_c2_20261218/review1229/task42/task42.py`, run on drc with harness `/storage/wxu/dopt/repo/harness`.
- Output: `done_c2/rev1229/task42/task42.{json,md}` (per episode). Local copy: `review1229/task42/drc/`. Means: `drc/agg42.md`, from `agg42.py`.

## Definitions

- **Calls** are the charged decisions, in order. Call 0 is the supplied start designs, counted the way `dopt.score.trajectory` counts them. B = 40.
- **First feasible call (ffc)** is the first call whose design is feasible. The script asserts that it equals `readout_d.episode`'s ffc in all 72 files.
- **Spreaders**:
  - count = number of regions that carry a sheet;
  - spreader cost = `diagnostics.native.cost_usd[1]`;
  - total = the objective (added cost, USD).
  - "@ffc" is the incumbent at the first feasible call. "@40" is the incumbent held at call 40, which is the design handed to the finisher.
- **q values**:
  - q@ffc and raw q_40 come from `readout_d.episode` on the record file.
  - Finished q_40 = `dopt.score.q_of` of the lower of the raw incumbent cost and the finisher's `end_format_r2` cost (when that is feasible). This is the `score_c2.py` rule.
- **Calls ffc+1..40** (they sum to 40 − ffc in every episode):
  - raised = a solve whose design is feasible and cheaper than the incumbent;
  - no gain = feasible, not cheaper;
  - infeasible = a solve whose design is infeasible;
  - refused;
  - malformed.
- **Revisits** are uncharged decisions between call ffc and call 40. They cost no call.
- **Refusal categories** are read from the refusal text, which for a bundle is the reason of its resulting design:
  - spacing = "footprints closer than" or "pads overlap";
  - keep-out = "overlaps keep-out";
  - edge = "edge clearance";
  - rail = a component on the cold-plate rail;
  - other = everything else, listed by kind.
  - No refusal carries reasons from two categories.

## 1-3. Spreaders, q, and calls after first feasible (means over seeds 0-2; per-seed rows in task42.md)

| line | board | ffc (s0,s1,s2) | spr n @ffc | spr cost @ffc | total @ffc | spr n @40 | spr cost @40 | total @40 | q@ffc | q40 raw | q40 fin | raised | no gain | infeas | refused | malformed | revisit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17 | 0108 | 13,1,18 | 13.67 | 26.756 | 26.756 | 2.00 | 4.171 | 4.332 | 0.579 | 0.768 | 0.790 | 9.67 | 0.67 | 13.00 | 5.33 | 0.67 | 1.67 |
| fcr1g17 | 0051 | 0,0,0 | 20.00 | 55.614 | 55.614 | 4.00 | 5.190 | 5.262 | 0.500 | 0.656 | 0.659 | 7.67 | 2.00 | 21.00 | 9.00 | 0.33 | 0.33 |
| fcr1g17 | 0031 | 0,0,0 | 20.00 | 10.437 | 10.437 | 4.33 | 1.927 | 1.985 | 0.500 | 0.744 | 0.753 | 14.33 | 2.00 | 12.67 | 10.67 | 0.33 | 0.00 |
| fcr1g17 | 0024 | 1,3,3 | 2.00 | 1.234 | 4.597 | 2.67 | 0.763 | 0.994 | 0.523 | 0.702 | 0.725 | 10.00 | 2.33 | 21.67 | 3.67 | 0.00 | 0.33 |
| fcr1g17 | 0044 | 5,5,14 | 7.67 | 14.738 | 14.738 | 0.67 | 0.121 | 0.211 | 0.579 | 0.889 | 0.892 | 11.67 | 1.00 | 14.33 | 4.67 | 0.33 | 1.00 |
| fcr1g17 | 0018 | 3,13,14 | 0.00 | 0.000 | 5.414 | 0.33 | 0.125 | 0.401 | 0.571 | 0.821 | 0.829 | 14.33 | 2.33 | 11.33 | 2.00 | 0.00 | 0.67 |
| fcr1g17 | all six | median 3.0 | 10.56 | 18.130 | 19.593 | 2.33 | 2.049 | 2.197 | 0.542 | 0.763 | 0.775 | 11.28 | 1.72 | 15.67 | 5.89 | 0.28 | 0.67 |
| base27b | 0108 | 12,5,8 | 0.33 | 0.057 | 0.335 | 0.00 | 0.000 | 0.026 | 0.805 | 0.965 | 0.966 | 13.33 | 4.67 | 8.33 | 1.00 | 2.00 | 52.67 |
| base27b | 0051 | 0,0,0 | 20.00 | 55.614 | 55.614 | 0.00 | 0.000 | 0.117 | 0.500 | 0.939 | 0.952 | 15.00 | 2.67 | 15.00 | 3.33 | 4.00 | 20.33 |
| base27b | 0031 | 0,0,0 | 20.00 | 10.437 | 10.437 | 0.33 | 0.102 | 0.373 | 0.500 | 0.842 | 0.844 | 15.67 | 9.67 | 9.67 | 2.67 | 2.33 | 2.33 |
| base27b | 0024 | 3,3,4 | 2.33 | 2.389 | 3.775 | 1.00 | 0.285 | 0.409 | 0.541 | 0.816 | 0.827 | 16.33 | 6.33 | 10.67 | 3.00 | 0.33 | 13.67 |
| base27b | 0044 | 5,10,10 | 2.00 | 0.452 | 0.505 | 0.00 | 0.000 | 0.124 | 0.817 | 0.922 | 0.924 | 10.00 | 7.00 | 10.67 | 1.00 | 3.00 | 8.67 |
| base27b | 0018 | 3,3,6 | 5.67 | 4.626 | 6.336 | 0.33 | 0.143 | 0.331 | 0.553 | 0.831 | 0.833 | 14.00 | 5.00 | 10.33 | 6.00 | 0.67 | 5.00 |
| base27b | all six | median 3.0 | 8.39 | 12.263 | 12.834 | 0.28 | 0.088 | 0.230 | 0.619 | 0.886 | 0.891 | 14.06 | 5.89 | 10.78 | 2.83 | 2.06 | 17.11 |
| teacher | 0108 | 4,3,2 | 4.33 | 9.183 | 9.183 | 0.00 | 0.000 | 0.039 | 0.644 | 0.943 | 0.949 | 15.33 | 4.33 | 16.00 | 1.33 | 0.00 | 0.67 |
| teacher | 0051 | 0,0,0 | 20.00 | 55.614 | 55.614 | 1.33 | 0.305 | 0.389 | 0.500 | 0.872 | 0.875 | 18.00 | 4.00 | 16.00 | 2.00 | 0.00 | 0.33 |
| teacher | 0031 | 0,0,0 | 20.00 | 10.437 | 10.437 | 0.33 | 0.138 | 0.330 | 0.500 | 0.863 | 0.867 | 15.33 | 4.67 | 15.00 | 5.00 | 0.00 | 0.00 |
| teacher | 0024 | 3,1,2 | 0.00 | 0.000 | 4.352 | 0.67 | 0.150 | 0.350 | 0.535 | 0.811 | 0.822 | 14.00 | 2.33 | 17.33 | 4.00 | 0.33 | 0.00 |
| teacher | 0044 | 3,3,5 | 6.00 | 7.391 | 7.391 | 0.00 | 0.000 | 0.160 | 0.656 | 0.908 | 0.919 | 12.33 | 2.00 | 16.33 | 5.67 | 0.00 | 0.00 |
| teacher | 0018 | 3,1,1 | 2.67 | 2.370 | 6.929 | 0.00 | 0.000 | 0.340 | 0.539 | 0.824 | 0.839 | 18.67 | 2.33 | 16.33 | 1.00 | 0.00 | 0.00 |
| teacher | all six | median 1.5 | 8.83 | 14.166 | 15.651 | 0.39 | 0.099 | 0.268 | 0.562 | 0.870 | 0.879 | 15.61 | 3.28 | 16.17 | 3.17 | 0.06 | 0.17 |
| cs4 | 0108 | 18,14,22 | 12.33 | 27.345 | 27.345 | 7.00 | 14.631 | 14.692 | 0.591 | 0.622 | not stored | 6.33 | 1.67 | 9.67 | 4.00 | 0.33 | 0.33 |
| cs4 | 0051 | 0,0,0 | 20.00 | 55.614 | 55.614 | 4.33 | 9.050 | 9.170 | 0.500 | 0.626 | not stored | 9.33 | 2.00 | 21.67 | 5.33 | 1.33 | 27.67 |
| cs4 | 0031 | 0,0,0 | 20.00 | 10.437 | 10.437 | 7.00 | 2.741 | 2.806 | 0.500 | 0.670 | not stored | 8.33 | 4.67 | 14.33 | 12.67 | 0.00 | 8.67 |
| cs4 | 0024 | 5,6,2 | 0.00 | 0.000 | 3.998 | 1.33 | 0.498 | 0.945 | 0.549 | 0.730 | not stored | 9.00 | 3.00 | 19.67 | 4.00 | 0.00 | 0.33 |
| cs4 | 0044 | 7,10,21 | 5.00 | 11.138 | 11.197 | 0.67 | 0.111 | 0.277 | 0.652 | 0.873 | not stored | 8.00 | 1.67 | 15.00 | 2.67 | 0.00 | 15.00 |
| cs4 | 0018 | 8,3,2 | 5.33 | 3.646 | 4.786 | 0.00 | 0.000 | 0.334 | 0.579 | 0.828 | not stored | 11.00 | 4.33 | 13.00 | 7.33 | 0.00 | 0.33 |
| cs4 | all six | median 4.0 | 10.44 | 18.030 | 18.896 | 3.39 | 4.505 | 4.704 | 0.562 | 0.725 | not stored | 8.67 | 2.89 | 15.56 | 6.00 | 0.28 | 8.72 |

The 0051 and 0031 rows with ffc 0 are boards whose supplied start is already feasible: a full 20-region spreader start, at 55.614 and 10.437 USD. Their "@ffc" values are that start in every line.

## 4. Refused calls by category (sums over the 18 episodes of each line)


| line | calls | spacing | keep-out | edge | rail | other (by kind) |
|---|---|---|---|---|---|---|
| fcr1g17 | 1-40 | 110 | 14 | 12 | 18 | 15 (argument count 7; k outside legal range 2; not a VERB(args) edit / unknown verb 2; sheet thickness out of range 1; sink pad leaves cold-plate zone 3) |
| fcr1g17 | after first feasible | 72 | 6 | 0 | 14 | 14 (argument count 7; k outside legal range 2; not a VERB(args) edit / unknown verb 2; sheet thickness out of range 1; sink pad leaves cold-plate zone 2) |
| base27b | 1-40 | 43 | 2 | 8 | 15 | 16 (empty bundle 3; k outside legal range 2; not a VERB(args) edit / unknown verb 7; sheet thickness out of range 2; sink pad leaves cold-plate zone 2) |
| base27b | after first feasible | 23 | 0 | 3 | 10 | 15 (empty bundle 3; k outside legal range 1; not a VERB(args) edit / unknown verb 7; sheet thickness out of range 2; sink pad leaves cold-plate zone 2) |
| teacher | 1-40 | 42 | 2 | 2 | 9 | 5 (k outside legal range 1; sheet thickness out of range 2; sink pad leaves cold-plate zone 2) |
| teacher | after first feasible | 39 | 2 | 2 | 9 | 5 (k outside legal range 1; sheet thickness out of range 2; sink pad leaves cold-plate zone 2) |
| cs4 | 1-40 | 105 | 7 | 15 | 23 | 17 (argument count 4; k outside legal range 2; not a VERB(args) edit / unknown verb 1; sheet thickness out of range 2; sink pad leaves cold-plate zone 7; unknown component 1) |
| cs4 | after first feasible | 66 | 1 | 6 | 18 | 17 (argument count 4; k outside legal range 2; not a VERB(args) edit / unknown verb 1; sheet thickness out of range 2; sink pad leaves cold-plate zone 7; unknown component 1) |

Each line's category totals equal its count of refused calls through call 40: fcr1g17 169, base27b 84, teacher 60, cs4 167.

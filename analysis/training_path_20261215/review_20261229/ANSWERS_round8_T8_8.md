# Round 8, Task 8.8: Task 4.2 counts on all ten held-out T4 boards; Job 4 stratified by n and start type

## Part 1: Task 4.2 counts on the four remaining boards (0025, 0057, 0084, 0091)

Built 12-29 14:10 on drc CPU (nice 19). Script `rev1229/task42/task42.py` with the board list given by env `BOARDS`;
the counting rules are those of Task 4.2 (`ANSWERS_round4_Task4_2.md`, definitions there), unchanged. The run covers all
ten boards, so the first six are re-counted from the same files: their rows equal the stored Task 4.2 rows for fcr1g17,
base 27B and teacher. cs4 now also has finished q_40, from its stored T4 finishes, which Task 8.6 built
(`fin/T4/<board>/cs4__*`, env `CS4_FIN=cs4`). Stored held-out episodes, seeds 0-2; lines fcr1g17, base 27B, teacher, cs4.
Outputs: `rev1229/task42/task42_10.{json,md}` (per episode; json sha256 a582a3f9366a) and `agg42_10.md` (means); repo
copies under `analysis/done_c2_20261218/review1229/r8/drc_out/rev1229/task42/`.

All four added boards start from a full 20-region spreader start, except 0084 (repair start, ffc 2-6).

### Per-board means over seeds, added boards

Column abbreviations: spr n = number of spreader sheets in the design; spr cost = cost of those sheets; @40 = in the
design held at call 40.

| line | board | ffc (s0,s1,s2) | spr n @40 | spr cost @40 | total @40 | q40 raw | q40 fin | raised | no gain | infeasible | refused | malformed | revisit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17 | 0025 | 0,0,0 | 0.67 | 0.460 | 1.091 | .763 | .773 | 15.67 | 3.67 | 13.33 | 7.00 | .33 | 1.00 |
| fcr1g17 | 0057 | 0,0,0 | 1.00 | 0.506 | 1.117 | .795 | .812 | 13.33 | 3.33 | 18.00 | 5.33 | .00 | .00 |
| fcr1g17 | 0084 | 6,4,4 | 0.00 | 0.000 | 0.030 | .930 | .930 | 19.00 | 1.67 | 13.00 | 1.67 | .00 | 14.67 |
| fcr1g17 | 0091 | 0,0,0 | 2.00 | 0.524 | 0.782 | .753 | .779 | 16.67 | 4.67 | 14.00 | 4.67 | .00 | .33 |
| base27b | 0025 | 0,0,0 | 0.33 | 0.162 | 0.452 | .825 | .837 | 13.33 | 8.33 | 10.67 | 4.00 | 3.67 | 1.67 |
| base27b | 0057 | 0,0,0 | 2.00 | 0.887 | 0.994 | .798 | .819 | 13.33 | 5.67 | 14.00 | 4.00 | 3.00 | 12.67 |
| base27b | 0084 | 4,3,3 | 0.00 | 0.000 | 0.012 | .983 | .984 | 13.00 | 7.33 | 13.67 | 2.00 | .67 | 3.67 |
| base27b | 0091 | 0,0,0 | 0.67 | 0.254 | 0.615 | .763 | .771 | 15.33 | 7.00 | 12.33 | 4.33 | 1.00 | 2.33 |
| teacher | 0025 | 0,0,0 | 0.33 | 0.192 | 0.554 | .807 | .816 | 18.33 | 2.00 | 16.00 | 3.67 | .00 | .33 |
| teacher | 0057 | 0,0,0 | 0.67 | 0.257 | 0.559 | .880 | .882 | 16.00 | 5.00 | 16.67 | 2.33 | .00 | .33 |
| teacher | 0084 | 2,3,2 | 0.00 | 0.000 | 0.015 | .970 | .970 | 16.67 | 1.33 | 18.67 | 1.00 | .00 | 25.67 |
| teacher | 0091 | 0,0,0 | 1.00 | 0.345 | 0.430 | .801 | .807 | 15.33 | 5.00 | 17.00 | 2.33 | .33 | .67 |
| cs4 | 0025 | 0,0,0 | 1.33 | 0.701 | 0.983 | .755 | .766 | 12.00 | 4.33 | 16.67 | 6.67 | .33 | 6.33 |
| cs4 | 0057 | 0,0,0 | 3.67 | 1.661 | 1.661 | .737 | .745 | 8.67 | 3.67 | 18.67 | 9.00 | .00 | .33 |
| cs4 | 0084 | 2,4,3 | 0.00 | 0.000 | 0.027 | .939 | .939 | 15.00 | 3.00 | 13.33 | 3.33 | .00 | 49.00 |
| cs4 | 0091 | 0,0,0 | 2.33 | 0.777 | 1.275 | .673 | .724 | 9.00 | 4.00 | 20.33 | 6.67 | .00 | .00 |

### Aggregates: first six (Task 4.2), added four, all ten

| line | boards | spr n @40 | spr cost @40 | total @40 | q40 raw | q40 fin | raised | no gain | infeasible | refused | malformed | revisit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17 | first six | 2.33 | 2.049 | 2.197 | .763 | .775 | 11.28 | 1.72 | 15.67 | 5.89 | .28 | .67 |
| fcr1g17 | added four | 0.92 | 0.372 | 0.755 | .810 | .824 | 16.17 | 3.33 | 14.58 | 4.67 | .08 | 4.00 |
| fcr1g17 | all ten | 1.77 | 1.379 | 1.620 | .782 | .794 | 13.23 | 2.37 | 15.23 | 5.40 | .20 | 2.00 |
| base27b | first six | 0.28 | 0.088 | 0.230 | .886 | .891 | 14.06 | 5.89 | 10.78 | 2.83 | 2.06 | 17.11 |
| base27b | added four | 0.75 | 0.326 | 0.519 | .842 | .853 | 13.75 | 7.08 | 12.67 | 3.58 | 2.08 | 5.08 |
| base27b | all ten | 0.47 | 0.183 | 0.346 | .868 | .876 | 13.93 | 6.37 | 11.53 | 3.13 | 2.07 | 12.30 |
| teacher | first six | 0.39 | 0.099 | 0.268 | .870 | .879 | 15.61 | 3.28 | 16.17 | 3.17 | .06 | .17 |
| teacher | added four | 0.50 | 0.198 | 0.390 | .865 | .869 | 16.58 | 3.33 | 17.08 | 2.33 | .08 | 6.75 |
| teacher | all ten | 0.43 | 0.139 | 0.317 | .868 | .875 | 16.00 | 3.30 | 16.53 | 2.83 | .07 | 2.80 |
| cs4 | first six | 3.39 | 4.505 | 4.704 | .725 | .738 | 8.67 | 2.89 | 15.56 | 6.00 | .28 | 8.72 |
| cs4 | added four | 1.83 | 0.785 | 0.987 | .776 | .794 | 11.17 | 3.75 | 17.25 | 6.42 | .08 | 13.92 |
| cs4 | all ten | 2.77 | 3.017 | 3.217 | .745 | .760 | 9.67 | 3.23 | 16.23 | 6.17 | .20 | 10.80 |

Calls after the first feasible call are split into raised / no gain / infeasible / refused / malformed. These five sum to
40 − ffc per episode; revisits are not charged. The ten-board q40 raw of fcr1g17 (.782), base 27B (.868) and teacher
(.868) equals their stored held-out T4 line values.

### Refused calls by category, all ten boards (sums over 30 episodes per line)

| line | calls | spacing | keep-out | edge | rail | other (by kind) |
|---|---|---|---|---|---|---|
| fcr1g17 | 1-40 | 155 | 15 | 13 | 27 | 24 (argument count 7; k outside legal range 2; not a VERB(args) edit / unknown verb 4; sheet thickness 2; sink pad leaves cold-plate zone 7; unknown component 1; unlisted 1) |
| fcr1g17 | after first feasible | 111 | 7 | 1 | 21 | 22 |
| base27b | 1-40 | 73 | 3 | 10 | 20 | 24 (argument count 1; empty bundle 3; k outside legal range 2; not a VERB(args) edit / unknown verb 11; sheet thickness 2; sink pad leaves cold-plate zone 4; unlisted 1) |
| base27b | after first feasible | 51 | 1 | 5 | 14 | 23 |
| teacher | 1-40 | 67 | 2 | 2 | 11 | 6 (k outside legal range 1; sheet thickness 2; sink pad leaves cold-plate zone 3) |
| teacher | after first feasible | 64 | 2 | 2 | 11 | 6 |
| cs4 | 1-40 | 164 | 8 | 18 | 36 | 20 (argument count 4; k outside legal range 2; not a VERB(args) edit / unknown verb 1; sheet thickness 2; sink pad leaves cold-plate zone 10; unknown component 1) |
| cs4 | after first feasible | 124 | 2 | 9 | 31 | 19 |

The two "unlisted" refusals are one each. fcr1g17, 0057, seed 1: a PLACE argument that does not parse as a number
("y must be a number, got '48.0); ROTATE(U2'"). base 27B, 0091, seed 0: "parent #2 does not exist". No refused call
carries reasons of more than one category.

## Part 2: Job 4 stratified by n and start type

The Job 4 reader (`rev1229/job4/read_job4.py`, sha256 414078e3; repo `analysis/done_c2_20261218/review1229/job4/`) now
reads each board's start type from the episode's supplied design:
- repair: the supplied start is infeasible;
- full-spreader: the supplied start is feasible, with a sheet on every spreader region;
- other feasible: the supplied start is feasible, but not every region carries a sheet.

It checks that every line and seed sees the same start type per board. It reports every group, and every n × start-type
cell, on all 24 boards and again on the 15 boards with stored v4.2 labels. The pairs mpr1 − fcr1g17 and base 27B −
fcr1g17 are among the pairs it tables. It was tested on the finished fcr1g17 line (`tables/test_r8_fcr1g17.md`) and then
installed for the reading chain (`chain_read.sh`, running), which runs it after each line.

Start types on the 24 Job 4 boards: 12 repair and 12 full-spreader; no board is "other feasible". Start type "repair"
agrees with q_0 = 0 on every board. On the 15 labelled boards there are 12 repair and 3 full-spreader starts.

Boards per n × start-type cell:

| n | repair (24) | full-spreader (24) | repair (15 labelled) | full-spreader (15 labelled) |
|---|---|---|---|---|
| 4 | 2 | 4 | 2 | 2 |
| 5 | 4 | 2 | 4 | 0 |
| 6 | 3 | 3 | 3 | 0 |
| 7 | 3 | 3 | 3 | 1 |

On the 15 labelled boards, the full-spreader stratum has only 3 boards (n4: 2, n7: 1).

### Pair mpr1 − fcr1g17 (PROVISIONAL; restated after the labels are frozen)

**Status**
- mpr1 line: 72 episodes, 0 failed footers, 12118 s of generation, ended 17:10:24.
- Read at 17:27:04: `rev1229/job4/tables/read_after_mpr1.{md,json}`. Repo copy: `analysis/done_c2_20261218/review1229/job4/tables/`.
- Labels `labels_table_after_mpr1.json`, md5 0bdec1fa:
  - The 9 new boards carry the v4.2 rule on the design set {fcr1g17, mpr1} so far. These labels change when cs3 and base 27B are added, which makes this pair provisional.
  - The 15 boards with stored v4.2 labels are unaffected.
- First-decision context md5 equals fcr1g17's on 72 of 72 mpr1 episodes.

**How to read the tables**
- Entries are d (se boards; se seeds). W/L counts boards on S_40.
- dS_40 = (a) + (b), split by the later first-feasible call of the two lines (`readout_d.split_ab`):
  - (a) covers calls before both lines are feasible;
  - (b) covers calls from then on, plus the .3 final term when both are feasible by call 40.

**All 24 boards**

| group | boards | dS_40 | (a) | (b) | d finished S_40 | dq_40 | d finished q_40 | W/L |
|---|---|---|---|---|---|---|---|---|
| all | 24 | −.009 (.008; .009) | −.008 (.006; .007) | −.001 (.004; .005) | −.009 (.008; .009) | −.003 (.003; .005) | −.004 (.003; .003) | 12/12 |
| n4 | 6 | −.014 (.013; .013) | −.016 (.011; .011) | +.001 (.003; .006) | −.014 (.013; .013) | −.003 (.002; .000) | −.002 (.001; .001) | 3/3 |
| n5 | 6 | −.025 (.024; .026) | −.017 (.020; .021) | −.007 (.004; .007) | −.026 (.024; .026) | −.008 (.006; .011) | −.011 (.008; .010) | 2/4 |
| n6 | 6 | −.012 (.011; .016) | −.004 (.004; .008) | −.008 (.009; .008) | −.012 (.010; .016) | −.008 (.006; .005) | −.008 (.005; .005) | 2/4 |
| n7 | 6 | +.017 (.011; .019) | +.006 (.010; .013) | +.011 (.010; .015) | +.016 (.010; .020) | +.008 (.010; .015) | +.003 (.007; .011) | 5/1 |
| start repair | 12 | −.021 (.014; .015) | −.015 (.012; .014) | −.006 (.004; .004) | −.021 (.014; .015) | −.008 (.004; .003) | −.007 (.003; .002) | 4/8 |
| start full-spreader | 12 | +.004 (.006; .005) | .000 | +.004 (.006; .005) | +.002 (.006; .005) | +.003 (.005; .007) | −.002 (.005; .005) | 8/4 |
| n4 × repair | 2 | −.051 (.022; .036) | −.047 (.018; .033) | −.004 (.004; .004) | −.051 (.021; .036) | −.002 (.001; .001) | −.001 (.001; .000) | 0/2 |
| n4 × full-spreader | 4 | +.004 (.004; .008) | .000 | +.004 (.004; .008) | +.004 (.004; .008) | −.004 (.002; .001) | −.002 (.002; .001) | 3/1 |
| n5 × repair | 4 | −.035 (.037; .035) | −.026 (.031; .032) | −.009 (.006; .004) | −.034 (.036; .034) | −.009 (.009; .009) | −.006 (.006; .006) | 1/3 |
| n5 × full-spreader | 2 | −.003 (.004; .012) | .000 | −.003 (.004; .012) | −.008 (.001; .012) | −.006 (.008; .017) | −.021 (.022; .019) | 1/1 |
| n6 × repair | 3 | −.008 (.019; .019) | −.008 (.008; .016) | +.001 (.014; .009) | −.007 (.019; .019) | −.009 (.010; .012) | −.008 (.009; .010) | 1/2 |
| n6 × full-spreader | 3 | −.017 (.013; .014) | .000 | −.017 (.013; .014) | −.017 (.013; .014) | −.008 (.010; .016) | −.007 (.008; .016) | 1/2 |
| n7 × repair | 3 | +.005 (.017; .026) | +.013 (.021; .025) | −.008 (.007; .009) | +.005 (.017; .026) | −.011 (.009; .006) | −.010 (.009; .006) | 2/1 |
| n7 × full-spreader | 3 | +.030 (.011; .021) | .000 | +.030 (.011; .021) | +.026 (.010; .019) | +.027 (.007; .027) | +.015 (.004; .020) | 3/0 |

**15 boards with stored v4.2 labels**
- There, "start repair" and its n × repair cells are the same 12 boards as on 24 boards, so their rows are identical to the rows above.
- The rows that differ:

| group | boards | dS_40 | (a) | (b) | d finished S_40 | dq_40 | d finished q_40 | W/L |
|---|---|---|---|---|---|---|---|---|
| all | 15 | −.013 (.012; .009) | −.012 (.010; .011) | −.001 (.005; .004) | −.013 (.012; .009) | −.006 (.004; .003) | −.005 (.003; .002) | 7/8 |
| n4 | 4 | −.024 (.018; .017) | −.023 (.015; .016) | −.000 (.003; .006) | −.023 (.018; .017) | −.004 (.002; .001) | −.002 (.002; .001) | 2/2 |
| n5 | 4 | −.035 (.037; .035) | −.026 (.031; .032) | −.009 (.006; .004) | −.034 (.036; .034) | −.009 (.009; .009) | −.006 (.006; .006) | 1/3 |
| n6 | 3 | −.008 (.019; .019) | −.008 (.008; .016) | +.001 (.014; .009) | −.007 (.019; .019) | −.009 (.010; .012) | −.008 (.009; .010) | 1/2 |
| n7 | 4 | +.015 (.016; .032) | +.010 (.016; .019) | +.006 (.015; .015) | +.015 (.016; .031) | −.004 (.009; .012) | −.005 (.008; .010) | 3/1 |
| start full-spreader | 3 | +.018 (.014; .016) | .000 | +.018 (.014; .016) | +.018 (.014; .015) | .000 (.008; .011) | +.001 (.006; .007) | 3/0 |
| n4 × full-spreader | 2 | +.004 (.000; .012) | .000 | +.004 (.000; .012) | +.005 (.001; .012) | −.007 (.002; .002) | −.004 (.005; .002) | 2/0 |
| n7 × full-spreader | 1 | +.047 (–; .048) | .000 | +.047 (–; .048) | +.045 (–; .046) | +.016 (–; .033) | +.011 (–; .024) | 1/0 |

**Line values, all 24 boards**

| line | S_40 | finished S_40 | q_40 | finished q_40 |
|---|---|---|---|---|
| fcr1g17 | .913 (.012; .003) | .915 (.011; .003) | .985 (.007; .004) | .990 (.005; .003) |
| mpr1 | .905 (.013; .006) | .906 (.013; .006) | .982 (.006; .002) | .985 (.005; .001) |

The per-board S_40 and the first-feasible calls (ffc) per seed are in `read_after_mpr1.md`.

The base 27B − fcr1g17 tables follow after the base 27B line and the label freeze. The cs3 line has been generating since 17:12.

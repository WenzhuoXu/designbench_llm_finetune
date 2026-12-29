# Round 1, Task 4.3 — T4 (10 held-out boards), stored episodes

Written 12-29 10:10. CPU on drc only (slurm-mcp j3841, `rev1229/run_rev.sh`, 229 s); no episode was run.

**Source and scale.** Every episode is rescored against the record file drc `/storage/wxu/done_c2/data/T4.jsonl`
(sha256 26ee7d18; T4 log scale) with `readout_d.episode` / `readout_d.split_ab`, the functions behind every stored pair3
table. Strict cells (`cells.load`): each line files 30, footers 30, failed 0, cells 30 on seeds 0-2. S_40 = .7 mean(q_1..q_40)
+ .3 q_40. (a) = calls before both episodes of a pair are feasible; (b) = the rest plus the .3 final term. SE given as
(se over problems, n = 10; se over seeds, n = 3). Script `analysis/done_c2_20261218/review1229/rev_t43.py` (repo branch
claude/wonderful-davinci-fedc16); output drc `/storage/wxu/done_c2/rev1229/tables/rev_T4_six.json` (seeds 0-2, six lines)
and `rev_T4_two.json` (cs3 / fcr1g17 seeds 0-8); rendered `.md` beside them and in the repo under
`analysis/done_c2_20261218/review1229/drc/tables/`. Check: cs4 − cs3 = +.059 equals the stored cs4 raw reading
(PATH.md:702) and fcr1g17 − cs3 = +.081 (.023; .031) equals the stored seeds 0-2 row; seeds 0-8 give +.094 (.033; .017) as
in BASELINES_C2.md.

**Episode dirs** (drc `/storage/wxu/done_c2/`): base9b `meas_9b/runs/episodes_T4/base_qwen35_9b`; base27b
`meas_27b/runs/episodes_T4/base_qwen38`; cs3 `seeds_ext/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b`; fcr1g17
`seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17`; cs4 `rev1229/cs4_sft/episodes_T4/cs4_qwen35_9b_ft1`
(copy of Orchard `dopt_b1_9b/cs4_eval/meas/runs/sft/episodes_T4/cs4_qwen35_9b_ft1` via Drive `xfer_rev1229/cs4_sft`,
rclone check 110/110); teacher `rev1229/teacher_dsv41f/T4_*` (copy of trace `done_c3/teacher/episodes/teacher_dsv41f`
via Drive `xfer_rev1229/teacher_dsv41f`, 102/102). Seed count: base9b, base27b, cs4, teacher have seeds 0-2 only; cs3 and
fcr1g17 have seeds 0-8 (table B).

## A. Six lines, seeds 0-2

| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | median first feasible call (all episodes) | think at budget / decision | decisions |
|---|---|---|---|---|---|---|
| base9b | 30 | .348 (.072 / .025) | 21/30 | 0 | .007 | 1369 |
| base27b | 30 | .782 (.020 / .015) | 30/30 | 1.5 | .521 | 1562 |
| cs3 | 30 | .597 (.035 / .023) | 29/30 | 0 | .077 | 1226 |
| fcr1g17 | 30 | .678 (.023 / .015) | 30/30 | 0.5 | .086 | 1260 |
| cs4 | 30 | .656 (.036 / .015) | 30/30 | 1.0 | .038 | 1517 |
| teacher | 30 | .792 (.021 / .004) | 30/30 | 0.5 | .000 | 1284 |

S_40 per board (mean over 3 seeds):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | .129 | .258 | .506 | .504 | .000 | .521 | .524 | .520 | .521 | .000 |
| base27b | .749 | .733 | .769 | .782 | .792 | .822 | .741 | .922 | .691 | .818 |
| cs3 | .659 | .627 | .618 | .595 | .533 | .569 | .658 | .758 | .622 | .328 |
| fcr1g17 | .661 | .635 | .696 | .663 | .713 | .611 | .705 | .836 | .697 | .565 |
| cs4 | .730 | .663 | .687 | .620 | .652 | .585 | .693 | .877 | .624 | .426 |
| teacher | .766 | .756 | .738 | .763 | .825 | .763 | .804 | .920 | .708 | .880 |

Feasible at call 40 (episodes / 3): every line 3/3 on every board except base9b (0018 1, 0024 2, 0044 0, 0108 0) and
cs3 (0108 2).

First feasible call per episode (seeds 0, 1, 2; None = never feasible; boards 0025, 0031, 0051, 0057, 0091 are feasible at
call 0 for every line, base9b included):

| line | 0018 | 0024 | 0044 | 0084 | 0108 |
|---|---|---|---|---|---|
| base9b | None, None, 14 | 10, None, 21 | None ×3 | 25, 12, 15 | None ×3 |
| base27b | 3, 3, 6 | 3, 3, 4 | 5, 10, 10 | 4, 3, 3 | 12, 5, 8 |
| cs3 | 4, 2, 2 | 6, 3, 8 | 11, 8, 34 | 11, 2, 13 | None, 19, 14 |
| fcr1g17 | 3, 13, 14 | 1, 3, 3 | 5, 5, 14 | 6, 4, 4 | 13, 1, 18 |
| cs4 | 8, 3, 2 | 5, 6, 2 | 7, 10, 21 | 2, 4, 3 | 18, 14, 22 |
| teacher | 3, 1, 1 | 3, 1, 2 | 3, 3, 5 | 2, 3, 2 | 4, 3, 2 |

Think budget reached per decision (forced close / decisions):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | .008 | .008 | .014 | .007 | .000 | .007 | .015 | .000 | .007 | .008 |
| base27b | .689 | .453 | .560 | .575 | .568 | .591 | .601 | .580 | .551 | .273 |
| cs3 | .042 | .000 | .008 | .039 | .185 | .065 | .000 | .050 | .016 | .375 |
| fcr1g17 | .033 | .033 | .065 | .025 | .154 | .157 | .058 | .018 | .033 | .296 |
| cs4 | .017 | .008 | .000 | .041 | .055 | .030 | .050 | .008 | .025 | .180 |
| teacher | .000 | .000 | .000 | .000 | .000 | .000 | .000 | .000 | .000 | .000 |

Paired differences, seeds 0-2 (seed k with seed k):

| pair | d (se problems; se seeds) | (a) | (b) | W/L over boards |
|---|---|---|---|---|
| fcr1g17 − cs3 | +.081 (.023; .031) | +.038 (.029; .024) | +.043 (.012; .020) | 10/0 |
| fcr1g17 − base9b | +.330 (.066; .039) | +.223 (.087; .040) | +.106 (.023; .009) | 10/0 |
| base27b − fcr1g17 | +.104 (.024; .001) | +.013 (.008; .009) | +.091 (.023; .010) | 9/1 |
| teacher − fcr1g17 | +.114 (.026; .011) | +.030 (.014; .012) | +.084 (.020; .002) | 10/0 |
| cs4 − cs3 | +.059 (.014; .011) | +.026 (.014; .017) | +.033 (.009; .007) | 10/0 |
| cs4 − fcr1g17 | −.022 (.019; .026) | −.005 (.012; .006) | −.017 (.012; .021) | 3/7 |

Per board, d = (a) + (b), mean over seeds 0-2:

| pair | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17 − cs3 | +.002 = −.081 + .083 | +.008 = .031 − .024 | +.077 = 0 + .077 | +.068 = 0 + .068 | +.180 = .122 + .058 | +.042 = 0 + .042 | +.047 = 0 + .047 | +.077 = .051 + .027 | +.076 = 0 + .076 | +.237 = .260 − .023 |
| fcr1g17 − base9b | +.532 = .465 + .067 | +.376 = .310 + .066 | +.190 = 0 + .190 | +.159 = 0 + .159 | +.713 = .713 + 0 | +.090 = 0 + .090 | +.181 = 0 + .181 | +.316 = .181 + .134 | +.176 = 0 + .176 | +.565 = .565 + 0 |
| base27b − fcr1g17 | +.088 = .072 + .016 | +.099 = −.009 + .108 | +.073 = 0 + .073 | +.119 = 0 + .119 | +.079 = .002 + .076 | +.211 = 0 + .211 | +.035 = 0 + .035 | +.086 = .019 + .067 | −.007 = 0 − .007 | +.253 = .043 + .210 |
| teacher − fcr1g17 | +.105 = .103 + .003 | +.121 = .004 + .117 | +.042 = 0 + .042 | +.099 = 0 + .099 | +.112 = .053 + .058 | +.152 = 0 + .152 | +.099 = 0 + .099 | +.084 = .030 + .054 | +.010 = 0 + .010 | +.315 = .112 + .203 |
| cs4 − cs3 | +.071 = −.015 + .086 | +.036 = .018 + .018 | +.069 = 0 + .069 | +.025 = 0 + .025 | +.120 = .066 + .054 | +.016 = 0 + .016 | +.035 = 0 + .035 | +.119 = .085 + .034 | +.002 = 0 + .002 | +.098 = .108 − .010 |
| cs4 − fcr1g17 | +.070 = .071 − .001 | +.029 = −.018 + .047 | −.008 = 0 − .008 | −.043 = 0 − .043 | −.061 = −.050 − .010 | −.026 = 0 − .026 | −.012 = 0 − .012 | +.041 = .022 + .019 | −.074 = 0 − .074 | −.138 = −.073 − .065 |

## B. cs3 and fcr1g17, seeds 0-8 (`rev_T4_two.json`)

| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | median first feasible call | think at budget / decision |
|---|---|---|---|---|---|
| cs3 | 90 | .583 (.043 / .014) | 86/90 | 0 | .063 |
| fcr1g17 | 90 | .677 (.022 / .008) | 90/90 | 0.5 | .082 |

fcr1g17 − cs3: d +.094 (.033; .017), (a) +.053 (.033; .017), (b) +.041 (.008; .009), W/L 9/1. Per board d = (a) + (b):
0018 +.032 = −.022 + .054; 0024 −.001 = .014 − .016; 0025 +.036 (b); 0031 +.066 (b); 0044 +.228 = .167 + .061;
0051 +.041 (b); 0057 +.070 (b); 0084 +.089 = .070 + .019; 0091 +.051 (b); 0108 +.331 = .302 + .028.
Median first feasible call cs3 / fcr1g17: 0018 4 / 10; 0024 6 / 3; 0044 10.5 / 6 (cs3 one never); 0084 6 / 5;
0108 24.5 / 13 (cs3 three never). Think at budget on 0108: cs3 .288, fcr1g17 .233; on 0044 .150 / .185; on 0051 .057 / .124.

## C. Where the gap between fcr1g17 and base27b / teacher sits (seeds 0-2)

Of base27b − fcr1g17 = +.104, (b) is +.091; of teacher − fcr1g17 = +.114, (b) is +.084. Five boards are feasible at call
0 for every line, so their whole difference is (b). The largest boards:

| board | base27b − fcr1g17 | teacher − fcr1g17 | fcr1g17 first feasible calls | fcr1g17 think at budget |
|---|---|---|---|---|
| 0108 | +.253 (.043 + .210) | +.315 (.112 + .203) | 13, 1, 18 (teacher 4, 3, 2) | .296 |
| 0051 | +.211 (0 + .211) | +.152 (0 + .152) | 0, 0, 0 | .157 |
| 0031 | +.119 (0 + .119) | +.099 (0 + .099) | 0, 0, 0 | .025 |
| 0024 | +.099 (−.009 + .108) | +.121 (.004 + .117) | 1, 3, 3 | .033 |
| 0044 | +.079 (.002 + .076) | +.112 (.053 + .058) | 5, 5, 14 (teacher 3, 3, 5) | .154 |
| 0018 | +.088 (.072 + .016) | +.105 (.103 + .003) | 3, 13, 14 (teacher 3, 1, 1) | .033 |
| 0091 | −.007 | +.010 | 0, 0, 0 | .033 |

What the fcr1g17 episodes do on these boards (counts summed over the three seeds; "charged" = decisions with outcome solve, refused or malformed;
"refused" = the environment refused the written action and the call is charged; no model refusal outcome exists in the
T4 records; actions counted per sub-action inside a BUNDLE):

| board | line | refused / charged | actions before the first feasible call | actions after the first feasible call |
|---|---|---|---|---|
| 0108 | fcr1g17 | 41 / 120 | PLACE 188, ADD_SPREADER 123, SET_REGION_K 72, ROTATE 59, MOVE_SINK 36 | REMOVE_SPREADER 101, PLACE 91, ADD_SPREADER 42, SET_REGION_K 34, MOVE_SINK 3, ROTATE 1 |
| 0108 | base27b | 14 / 113 | PLACE 114, MOVE_SINK 32, ROTATE 13, SET_REGION_K 13, ADD_SPREADER 7, REMOVE_SPREADER 4 | SET_REGION_K 82, PLACE 36, ROTATE 6, MOVE_SINK 6, REMOVE_SPREADER 1 |
| 0108 | teacher | 4 / 120 | PLACE 28, ADD_SPREADER 21, ROTATE 10, MOVE_SINK 8, REMOVE_SPREADER 2 | SET_REGION_K 136, PLACE 36, MOVE_SINK 15, REMOVE_SPREADER 13, ROTATE 10, ADD_SPREADER 2 |
| 0051 | fcr1g17 | 27 / 120 | (feasible at call 0) | REMOVE_SPREADER 157, PLACE 89, SET_REGION_K 76, ADD_SPREADER 47, MOVE_SINK 8, ROTATE 3 |
| 0051 | base27b | 10 / 120 | (feasible at call 0) | REMOVE_SPREADER 219, ADD_SPREADER 153, SET_REGION_K 118, PLACE 75, MOVE_SINK 3, ROTATE 3 |
| 0051 | teacher | 6 / 120 | (feasible at call 0) | REMOVE_SPREADER 78, SET_REGION_K 73, ADD_SPREADER 48, PLACE 37, MOVE_SINK 3 |
| 0031 | fcr1g17 | 32 / 120 | (feasible at call 0) | REMOVE_SPREADER 400, PLACE 194, ADD_SPREADER 177, MOVE_SINK 51, SET_REGION_K 13, ROTATE 8 |
| 0031 | base27b | 8 / 120 | (feasible at call 0) | REMOVE_SPREADER 127, PLACE 108, ADD_SPREADER 105, SET_REGION_K 34, MOVE_SINK 29, ROTATE 3 |
| 0031 | teacher | 15 / 120 | (feasible at call 0) | ADD_SPREADER 303, PLACE 137, REMOVE_SPREADER 85, SET_REGION_K 54, MOVE_SINK 28, ROTATE 4 |
| 0024 | fcr1g17 | 12 / 120 | SET_REGION_K 21, PLACE 14, ADD_SPREADER 7, MOVE_SINK 1 | ADD_SPREADER 109, SET_REGION_K 82, PLACE 54, REMOVE_SPREADER 42, MOVE_SINK 7 |
| 0024 | base27b | 13 / 120 | PLACE 35, ADD_SPREADER 26, SET_REGION_K 22, MOVE_SINK 2, REMOVE_SPREADER 2, ROTATE 1 | SET_REGION_K 66, PLACE 43, ADD_SPREADER 42, REMOVE_SPREADER 32, MOVE_SINK 22, ROTATE 1 |
| 0024 | teacher | 12 / 120 | SET_REGION_K 22, PLACE 15, MOVE_SINK 1 | SET_REGION_K 120, PLACE 84, ADD_SPREADER 49, REMOVE_SPREADER 12, MOVE_SINK 8, ROTATE 2 |
| 0044 | fcr1g17 | 26 / 120 | PLACE 96, ADD_SPREADER 44, MOVE_SINK 9, ROTATE 5 | PLACE 82, ADD_SPREADER 64, REMOVE_SPREADER 49, SET_REGION_K 21, MOVE_SINK 6, ROTATE 4 |
| 0044 | base27b | 14 / 120 | PLACE 85, ADD_SPREADER 35, ROTATE 17, SET_REGION_K 15, REMOVE_SPREADER 12, MOVE_SINK 10 | SET_REGION_K 79, PLACE 48, MOVE_SINK 15, ADD_SPREADER 9, REMOVE_SPREADER 6, ROTATE 4 |
| 0044 | teacher | 18 / 120 | PLACE 37, ADD_SPREADER 36, REMOVE_SPREADER 6, ROTATE 4, MOVE_SINK 1 | PLACE 121, SET_REGION_K 119, ADD_SPREADER 54, REMOVE_SPREADER 36, MOVE_SINK 5 |
| 0018 | fcr1g17 | 31 / 120 | PLACE 196, SET_REGION_K 138, MOVE_SINK 50, ROTATE 12, ADD_SPREADER 12 | SET_REGION_K 167, PLACE 27, MOVE_SINK 13, ADD_SPREADER 10, ROTATE 1, REMOVE_SPREADER 1 |
| 0018 | base27b | 25 / 120 | PLACE 78, ADD_SPREADER 29, MOVE_SINK 20, SET_REGION_K 16, ROTATE 10 | PLACE 65, SET_REGION_K 64, ADD_SPREADER 45, MOVE_SINK 32, REMOVE_SPREADER 29, ROTATE 8, SET_SPREADER 2 |
| 0018 | teacher | 5 / 120 | PLACE 35, ADD_SPREADER 22, SET_REGION_K 16, MOVE_SINK 10, ROTATE 2 | SET_REGION_K 210, ADD_SPREADER 48, PLACE 13, MOVE_SINK 12, REMOVE_SPREADER 8 |

Outcome kinds over all ten boards, seeds 0-2 (summed from `rev_T4_six.json`):

| line | refused | malformed | unfinished | revisit (uncharged) |
|---|---|---|---|---|
| base9b | 326 | 125 | 0 | 169 |
| base27b | 130 | 67 | 0 | 369 |
| cs3 | 294 | 5 | 0 | 26 |
| fcr1g17 | 234 | 12 | 0 | 60 |
| cs4 | 246 | 8 | 0 | 325 |
| teacher | 88 | 2 | 0 | 84 |

base27b's 158 revisits on 0108 and cs4's 147 on 0084 are the largest single-board revisit counts.

## Not measured

- cs4, base27b, teacher and base9b on T4 seeds 3-8: not measured (no stored episodes).
- A per-call cause of the (b) gap (which design change made base27b / teacher end lower): not tabulated here; the stored
  per-call designs and objectives are in the episode files named above.

# Round 1, Task 4.3 — T2pub (10 held-out problems), stored episodes

Written 12-29 10:20. CPU on drc only (slurm-mcp j3841); no episode was run.

**Source and scale.** Every episode rescored against drc `/storage/wxu/done_c2/data/T2pub.jsonl` (sha256 46b3048a, T2pub
linear) with `readout_d.episode` / `split_ab` (same functions as the stored pair3 tables); strict cells: every line files,
footers and cells complete, failed 0. SE = (se over problems, n = 10; se over seeds, n = 3 or 6). Outputs drc
`/storage/wxu/done_c2/rev1229/tables/rev_T2pub_six.json` (six lines, seeds 0-2), `rev_T2pub_two_0-5.json` and
`rev_T2pub_two_3-5.json` (cs3 / fcr1g17); rendered `.md` in the repo under `analysis/done_c2_20261218/review1229/drc/tables/`.
Checks: fcr1g17 − cs3 = +.058 (0-2), +.004 (3-5), +.031 (0-5) and cs4 − cs3 = +.049 (.018; .024) equal the stored rows
(BASELINES_C2.md T2pub section; PATH.md:703).

**Episode dirs** (drc `/storage/wxu/done_c2/`): base9b `meas_9b/runs/episodes_T2pub/base_qwen35_9b`; base27b
`meas_27b/runs/episodes_T2pub/base_qwen38`; cs3 `seeds_ext/meas_cs3_T2pub/runs/sft/episodes_T2pub/cs3_qwen35_9b` (seeds 0-5);
fcr1g17 `seeds_ext/meas_fcr1g17_T2pub/runs/episodes_T2pub/fcr1_qwen35_9b_g17` (seeds 0-5); cs4
`rev1229/cs4_sft/episodes_T2pub/cs4_qwen35_9b_ft1` (Drive copy of Orchard `dopt_b1_9b/cs4_eval/meas/runs/sft`); teacher
`rev1229/teacher_dsv41f/T2pub_*` (Drive copy of trace `done_c3/teacher/episodes/teacher_dsv41f`). base9b, base27b, cs4,
teacher: seeds 0-2 only; cs3, fcr1g17: seeds 0-5.

## A. Six lines, seeds 0-2

| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | think at budget / decision |
|---|---|---|---|---|
| base9b | 30 | .612 (.018 / .018) | 30/30 | .002 |
| base27b | 30 | .671 (.021 / .010) | 30/30 | .422 |
| cs3 | 30 | .694 (.013 / .007) | 30/30 | .005 |
| fcr1g17 | 30 | .752 (.024 / .011) | 30/30 | .005 |
| cs4 | 30 | .743 (.014 / .018) | 30/30 | .000 |
| teacher | 30 | .770 (.015 / .009) | 30/30 | .000 |

Every episode of every line is feasible from call 0 except problem 15 (first feasible call 1-2 for all lines), so (a) is
.000-.003 in every pair and the differences sit in (b).

S_40 per problem (mean over seeds 0-2):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | .583 | .568 | .542 | .588 | .569 | .655 | .642 | .614 | .738 | .620 |
| base27b | .829 | .687 | .639 | .666 | .654 | .656 | .654 | .580 | .617 | .726 |
| cs3 | .626 | .668 | .679 | .761 | .722 | .648 | .711 | .694 | .715 | .722 |
| fcr1g17 | .768 | .852 | .835 | .866 | .737 | .694 | .701 | .731 | .631 | .709 |
| cs4 | .743 | .810 | .793 | .797 | .717 | .692 | .723 | .742 | .679 | .736 |
| teacher | .848 | .800 | .808 | .759 | .727 | .807 | .719 | .771 | .695 | .767 |

Paired differences, seeds 0-2:

| pair | d (se problems; se seeds) | (a) | (b) | W/L |
|---|---|---|---|---|
| fcr1g17 − cs3 | +.058 (.027; .007) | +.001 | +.057 (.027; .007) | 7/3 |
| fcr1g17 − base9b | +.140 (.040; .015) | .000 | +.140 | 9/1 |
| base27b − fcr1g17 | −.082 (.029; .020) | .000 | −.082 | 2/8 |
| teacher − fcr1g17 | +.018 (.021; .009) | .000 | +.018 | 6/4 |
| cs4 − cs3 | +.049 (.018; .024) | +.001 | +.048 (.018; .024) | 8/2 |
| cs4 − fcr1g17 | −.009 (.012; .028) | .000 | −.009 | 4/6 |

Per problem d (seeds 0-2):

| pair | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17 − cs3 | +.142 | +.185 | +.156 | +.105 | +.015 | +.045 | −.010 | +.037 | −.083 | −.013 |
| cs4 − cs3 | +.117 | +.142 | +.114 | +.037 | −.005 | +.044 | +.012 | +.048 | −.036 | +.014 |
| cs4 − fcr1g17 | −.025 | −.043 | −.042 | −.068 | −.020 | −.002 | +.022 | +.011 | +.047 | +.027 |
| base27b − fcr1g17 | +.061 | −.165 | −.195 | −.200 | −.083 | −.038 | −.047 | −.151 | −.015 | +.018 |
| teacher − fcr1g17 | +.079 | −.052 | −.027 | −.107 | −.010 | +.113 | +.019 | +.040 | +.064 | +.058 |

**Where cs4's +.049 sits.** All in (b) (+.048; (a) +.001). Problems 03, 09, 15 give +.117, +.142, +.114 (sum .373 of the
ten-problem sum .487); the other seven sum to +.114. The same three problems carry fcr1g17 − cs3 on seeds 0-2 (+.142,
+.185, +.156).

## B. fcr1g17 − cs3 on seeds 0-2 against seeds 3-5

| seeds | cs3 S_40 | fcr1g17 S_40 | d (se problems; se seeds) | (a) | (b) | W/L |
|---|---|---|---|---|---|---|
| 0-2 | .694 (.013 / .007) | .752 (.024 / .011) | +.058 (.027; .007) | +.001 | +.057 | 7/3 |
| 3-5 | .705 (.023 / .004) | .709 (.018 / .024) | +.004 (.024; .023) | .000 | +.004 | 4/6 |
| 0-5 | .700 (.014 / .004) | .731 (.017 / .015) | +.031 (.020; .016) | .000 | +.031 | 6/4 |

Per seed, mean d over the ten problems: seed 0 +.045, 1 +.062, 2 +.067, 3 +.004, 4 −.036, 5 +.045.

Per problem, S_40 of each line and d on the two seed sets:

| problem | cs3 0-2 | cs3 3-5 | fcr1g17 0-2 | fcr1g17 3-5 | d 0-2 | d 3-5 | d per seed 0..5 |
|---|---|---|---|---|---|---|---|
| 03 | .626 | .781 | .768 | .817 | +.142 | +.036 | +.209, +.033, +.185, +.028, −.044, +.124 |
| 09 | .668 | .771 | .852 | .769 | +.185 | −.001 | +.243, +.250, +.061, −.020, +.053, −.038 |
| 15 | .679 | .710 | .835 | .732 | +.156 | +.022 | +.139, +.196, +.133, +.046, −.094, +.116 |
| 21 | .761 | .733 | .866 | .670 | +.105 | −.063 | +.082, +.125, +.108, −.189, −.087, +.086 |
| 27 | .722 | .731 | .737 | .680 | +.015 | −.051 | −.062, +.085, +.023, −.062, −.115, +.025 |
| 33 | .648 | .567 | .694 | .677 | +.045 | +.110 | −.011, +.040, +.108, +.153, +.068, +.108 |
| 39 | .711 | .690 | .701 | .658 | −.010 | −.032 | −.072, +.111, −.070, −.194, +.042, +.056 |
| 45 | .694 | .588 | .731 | .719 | +.037 | +.131 | +.035, +.043, +.034, +.172, +.108, +.112 |
| 51 | .715 | .747 | .631 | .746 | −.083 | −.001 | −.084, −.193, +.027, +.095, −.027, −.071 |
| 57 | .722 | .734 | .709 | .624 | −.013 | −.110 | −.029, −.071, +.059, +.004, −.264, −.071 |

On 03, 09, 15, 21 the seeds 0-2 difference is +.105 to +.185 and the seeds 3-5 difference −.063 to +.036; on 33 and 45 it
is larger on seeds 3-5 (+.110, +.131) than on 0-2 (+.045, +.037).

Run provenance of the two seed sets (as recorded in BASELINES_C2.md and K_RECORD.md): seeds 0-2 are the stored Orchard
episodes (cs3 lab27/step5/cs3_ref/T2pub; fcr1g17 fcr1_eval, four servers); seeds 3-5 ran 12-29 on drc GPU 4, one vLLM
server per line (cs3 base + run3 LoRA sha1 072eadbc1d5d; fcr1g17 merged bf16). First prompts are md5-equal across both
lines on seeds 0-5 (120 episodes). Think at budget per decision: seeds 0-5 cs3 .005, fcr1g17 .007; seeds 3-5 cs3 .004,
fcr1g17 .008.

## Not measured

- base27b, teacher, cs4, base9b on T2pub seeds 3-5: not measured (no stored episodes).

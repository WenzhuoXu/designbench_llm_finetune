# Step 4 (j3540) minus cs3 (j3522) on the final T4 v4.2 held-out file, nine common problems (coordinator 12-13 10:1x)

Problem file: final v4.2 held-out (stdeval labels final; md5 6b967bd3; drc /storage/wxu/dopt/t4rev/v42_final/heldout.jsonl).
Paired on the nine problems it shares with the prelim file (T4_board_0108 has no episodes in either run; j3522 / j3540's
T4_board_0060 episodes are not used). Seeds 0-2, B 40, record scale T4 log. CPU only, stored episodes (drc t4r2/fin9).

- dopt.rescore: S_B cs3 .627, step 4 .689; paired +.063 (se .018 over problems, 9 W / 0 L). Linear scale: .795 / .839,
  +.044 (se .013, 8 / 1).
- t4pair3.py (as tables_s4.sh; (a) = calls before both episodes of a pair are feasible, (b) = calls from then on plus the
  .3 final term):

| cell | n | d (se problems; se seeds) | (a) | (b) |
|---|---|---|---|---|
| all | 9 | +.063 (.018; .019) | +.009 (.012; .014) | +.053 (.013; .031) |
| without T4_board_0044 | 8 | +.051 (.015; .034) | -.000 (.008; .010) | +.051 (.015; .036) |
| repair starts (0018, 0024, 0044, 0084) | 4 | +.083 (.028; .016) | +.021 (.028; .032) | +.062 (.014; .043) |
| headroom starts (0025, 0031, 0051, 0057, 0091) | 5 | +.046 (.022; .035) | .000 | +.046 (.022; .035) |

Per seed (all 9): d +.049 / +.099 / +.039; (b) +.045 / +.111 / +.004.
Per problem d (mean over seeds): 0018 +.062, 0024 +.027, 0025 +.018, 0031 +.027, 0044 +.160, 0051 +.130, 0057 +.004,
0084 +.083, 0091 +.053.

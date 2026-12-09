## Update 15:35 (12-09): cap2 (step 44) held-out at three seeds (Orchard job 184111, meas_rl9b_cap44/seed3_vs_cs3.md and seed3_vs_cap1.md, read at the source; 120 / 120 episodes, 0 excluded)

| | all | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|
| cs3 three-seed mean | .727 | .762 | .791 | .706 | .648 |
| cap1 mean | .713 | .750 | .757 | .724 | .619 |
| cap2 seeds 0 / 1 / 2 | .709 / .709 / .663 | .761 / .722 / .763 | .762 / .795 / .742 | .684 / .693 / .667 | .630 / .624 / .481 |
| cap2 mean | .694 | .748 | .767 | .681 | .578 |
| cap2 - cs3, paired seed by seed (se seeds; se problems) | -.033 (.016; .015) | -.013 (.033; .024) | -.025 (.020; .022) | -.025 (.018; .039) | -.070 (.085; .031) |
| (a) before both feasible (se problems; se pairs) | +.002 (.008; .013) | +.002 (.016; .022) | -.001 (.003; .002) | +.025 (.021; .017) | -.017 (.020; .064) |
| (b) after, incl. final term | -.036 (.010; .004) | -.015 (.011; .012) | -.024 (.023; .018) | -.050 (.026; .016) | -.053 (.016; .025) |
| cap2 - cap1, paired seed by seed (se seeds; se problems) | -.019 (.011; .013) | -.002 (.010; .029) | +.009 (.010; .023) | -.043 (.015; .020) | -.040 (.032; .027) |
| (a) before both feasible (se problems; se pairs) | -.009 (.005; .010) | -.009 (.011; .005) | -.002 (.003; .003) | -.001 (.004; .007) | -.026 (.014; .031) |
| (b) after, incl. final term | -.009 (.010; .001) | +.007 (.019; .015) | +.011 (.023; .010) | -.042 (.020; .011) | -.014 (.018; .013) |

- W/L against the cs3 three-seed mean: all 10 / 30, T4 1 / 9. Seed pairs, all: -.004 / -.036 / -.059. Without T4_board_0044:
  all -.032 (.007; .015) against cs3, -.016 against cap1. T4_board_0044: cap2 .544 / .566 / .000 (seed 2 never feasible).
- Branch value for stage 64: T2 (b) against cs3 = -.0241 (se problems .023, se pairs .018; pairs -.047 / +.012 / -.038).
  RECOVERED iff >= -.010: NOT RECOVERED. Recorded in Orchard dopt_b1_9b/cap4_prep/T2_AFTER_FEAS.txt (Drive copy
  orchard/project/dopt_b1_9b/cap4_prep); stage 64 reads it and runs configs/b1_9b_cap4nr.yaml.
- Behaviour, pooled over three seeds, cs3 -> cap1 -> cap2: refused per episode 2.78 -> 1.18 -> 1.06 (T4 8.87 -> 3.57 -> 2.53;
  T2 .73 -> .03 -> .50); never feasible 2 -> 0 -> 2 (cap2: both T4, seed 2); first feasible call 3.14 -> 2.92 -> 2.69;
  malformed + unfinished per episode .47 -> .13 -> .47 (cap2 T4 seed 2: 3.2); forced close per decision .034 -> .010 -> .044;
  think tokens per decision 2,447 -> 1,797 -> 2,817 (T1 2,227 -> 1,756 -> 2,849, T2 2,149 -> 1,246 -> 2,558,
  T3 3,043 -> 2,475 -> 3,527, T4 2,370 -> 1,711 -> 2,332).
- Reading: cap2 did not recover the after-feasibility loss. In T2, the family it trained, (b) moved +.011 from cap1
  (-.035 -> -.024 against cs3), short of the -.010 line; the overall after-feasibility part stays at -.036 against cs3.
  T3, which cap2 gave only repair starts, lost a further .042 after feasibility against cap1. Think tokens and forced
  closes rose above cs3's level.
- Run: Orchard, 1 H100, vLLM 0.29.0 as on drc, merged_run3 sha1 = drc's, max-num-seqs 64 (drc 48), seeds 0-2 at once.
  meas_rl9b_cap44 and the tables are on Drive (gdrive:dopt_backup/orchard/project/dopt_b1_9b/rl9beval_orch/meas_rl9b_cap44).

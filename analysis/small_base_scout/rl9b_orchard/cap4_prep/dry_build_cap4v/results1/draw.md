# cap4v dry build: one update's starts (b1_9b_cap4v.yaml)

State /project/community/wxu2/dopt_b1_9b/cap2/ckpt_gpg/global_step_44/data.pt (sampler update 44, 823 learner entries); pool /project/community/wxu2/dopt_b1_9b/pool_r3h_9b/pool.jsonl; 64 starts drawn, nothing written back. dopt_fam_fix_lrn {'T1': [8, 8], 'T2': [8, 8], 'T3': [8, 8], 'T4': [8, 8]}, dopt_fix_per_stratum 1, dopt_fix_min_entries 20.

| family | drawn | fixed | learner | cells | fixed starts by phase-call bin | eligible fixed strata | problems |
|---|---|---|---|---|---|---|---|
| T1 | 16 | 8 | 8 | T1|improve 4, T1|repair 12 | improve|c0:1 improve|c1:1 improve|c2:1 improve|c3:1 repair|c0:1 repair|c1:1 repair|c2:1 repair|c3:1 | 8 (improve|c0 improve|c1 improve|c2 improve|c3 repair|c0 repair|c1 repair|c2 repair|c3) | 16 |
| T2 | 16 | 8 | 8 | T2|improve 12, T2|repair 4 | improve|c0:1 improve|c1:1 improve|c2:1 improve|c3:1 repair|c0:4 | 5 (improve|c0 improve|c1 improve|c2 improve|c3 repair|c0) | 16 |
| T3 | 16 | 8 | 8 | T3|improve 7, T3|repair 9 | improve|c0:2 improve|c1:2 improve|c2:2 improve|c3:1 repair|c0:1 | 5 (improve|c0 improve|c1 improve|c2 improve|c3 repair|c0) | 10 |
| T4 | 16 | 8 | 8 | T4|improve 8, T4|repair 8 | improve|c0:1 improve|c1:1 improve|c2:1 improve|c3:3 repair|c0:1 repair|c1:1 | 6 (improve|c0 improve|c1 improve|c2 improve|c3 repair|c0 repair|c1) | 12 |

Total 64: fixed 32, learner 32.


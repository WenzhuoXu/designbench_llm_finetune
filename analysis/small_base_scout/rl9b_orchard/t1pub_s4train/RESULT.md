# lab27 step 4 on T1pub train (drc j3543, 12-13 07:24 -> 09:15, GPU 4)

9 circuits (trace data/families/t1pub_v1/train.jsonl, md5 3114ee6f) x seeds 0-2, B 40, the harness copy and solver stack of
the T1pub cs3 run j3525 (ngspice 44.2, sky130 tt), adapter lab27s4/final sha1 28206962e467.
- design0 check: 8/9 bitwise. T1pub_Alfio_RAFFC is text-equal, with only two NaN-vs-NaN diagnostics (sr_fall, sr_rise)
  differing. Both checks (check_t1pub_train.sh and the measurement's family check, through nan_ok.py) accept that case.
- Episodes: drc /home/wxu/dopt_9b/t1pub/meas_s4train/runs/sft/episodes_T1pub/lab27s4_qwen35_9b (27).
- Readout: meas_s4train/readout_t1pub_s4train.{md,json}.

| circuit | seed | valid | first call meeting all 11 limits | feasible / 40 | best / design0 | best / better |
|---|---|---|---|---|---|---|
| Alfio_RAFFC | 0 / 1 / 2 | .90 / .95 / .98 | none / none / none | 0 / 0 / 0 | - (design0 has no objective) | - |
| HoiLee_AFFC | 0 / 1 / 2 | 1.00 / .97 / .95 | 12 / 20 / none | 11 / 11 / 0 | 8.58 / 11.33 / - | 1.47 / 1.94 / - |
| Leung_DFCFC1 | 0 / 1 / 2 | .93 / 1.00 / .98 | 33 / none / 39 | 7 / 0 / 1 | .46 / - / .23 | .38 / - / .19 |
| Leung_DFCFC2 | 0 / 1 / 2 | .97 / .97 / .97 | 4 / 15 / 7 | 14 / 9 / 16 | 6.98 / 4.28 / 4.50 | .86 / .53 / .55 |
| Leung_NMCF | 0 / 1 / 2 | .98 / .95 / 1.00 | 27 / 13 / 28 | 7 / 12 / 7 | .86 / .85 / 1.27 | .32 / .32 / .48 |
| Leung_NMCNR | 0 / 1 / 2 | .97 / .97 / .97 | none / 39 / 14 | 0 / 2 / 10 | - / .45 / 2.37 | - / .45 / 2.37 |
| Qu2017_AZC | 0 / 1 / 2 | .95 / .93 / .98 | none / none / none | 0 / 0 / 0 | - | - |
| Ramos_PFC | 0 / 1 / 2 | .97 / 1.00 / 1.00 | 5 / 8 / 15 | 10 / 20 / 11 | .84 / 1.99 / 1.03 | .37 / .88 / .46 |
| Yan_AZ | 0 / 1 / 2 | .97 / .90 / .98 | none / none / none | 0 / 0 / 0 | - | - |

- Overall:
  - valid share pooled .967;
  - 15/27 episodes reach a call meeting all 11 limits;
  - best above `better` in 3/27 (HoiLee s0, s1; NMCNR s2);
  - 0 disagreements between the feasible flag and the 11-limit count.
- design0 meets 2-10 of the 11 limits; every design0 is infeasible.
- Episodes that never meet all 11 limits still get within one limit: their best design meets 9-10 of 11.

## What the T1pub cell rewards read from the problem file (lab27_reward.py = dopt_rl/reward.py)

- Improve: r = max(0, FOM gain of the incumbent) / s_P, linear (only T4|improve is log).
  - s_P = |design0 reading0 objective|: 446 (DFCFC2) to 193,854 (Yan_AZ).
  - T1pub_Alfio_RAFFC has no design0 objective and no prior_evals. No T1pub design0 is feasible, so there is no family
    unit either, and objective_scale raises ValueError for it at pool build.
- Repair: r = 0.5 (V_before - V_after)+; at the first feasible design, r = 0.5 V_before + 0.5.
  - V = sum over the record's 11 limits of log1p(min(max(0, -margin), 1000)).
  - margin = (limit - value) / |limit| from the reading.
- Neither cell reads `ordinary` or `better`.

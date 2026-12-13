# cs3 on T1pub held-out (drc j3525, 12-13 03:19-04:30)

Setup:
- trace's ngspice 44.2 / sky130 tt / AnalogGym stack, copied to drc; bitwise on all 4 design0 readings before the run
  (j3524). The measurement's own solver check was exact.
- 4 circuits x seeds 0-2, B 40, cs3 adapter 072eadbc1d5d.
- All 12 episodes finished.

Results:
- Valid share pooled .975 (refused 12 of 489 decisions; no malformed reply).
- A call meeting all 11 limits: 9/12 episodes.
  - Peng_IAC: calls 9, 11, 11. Peng_ACBC: 19, 13, 8. Fan_SMC: 14, none, 18. Sau_CFCC: none, none, 35.
  - The feasible flag agrees with the 11-limit margin count on every call.
- Feasible designs of 40:
  - Fan_SMC 13 / 0 / 4;
  - Peng_ACBC 8 / 13 / 13;
  - Peng_IAC 9 / 15 / 15;
  - Sau_CFCC 0 / 0 / 5.
- Best objective (FOML + FOMS, max) against design0 and `better`:

  | circuit | design0 (infeasible) | `better` | best, seeds 0/1/2 |
  |---|---|---|---|
  | Fan_SMC | 450.9 | 22,532 | 789.9 / - / 899.7 |
  | Peng_ACBC | 982.2 | 20,334 | 2,915 / 2,928 / 2,680 |
  | Peng_IAC | 10,008 | 7,708 | 6,030 / 12,130 / 6,449 |
  | Sau_CFCC | 11,748 | 13,385 | - / - / 16,304 |

  - Best is above `better` in 2/12 episodes: Peng_IAC s1 (x1.57) and Sau_CFCC s2 (x1.22).
  - Fan_SMC and Peng_ACBC reach .035-.144 of `better`.

Per-episode table and three first replies: drc t1pub/meas_cs3/readout_t1pub.md.

## Replay (dopt verify, every call re-solved; ended 04:50)

Error counts:
- No reading mismatch: objective, the 11 limits and feasibility match on every call of all 12 episodes.
- 225 replies in 11 of 12 episodes: "stored request differs from the prompt rebuilt from the state".
- 4 episodes: "finished episode without a score" (Peng_ACBC and Sau_CFCC have no `ordinary` yet).

Traced on Peng_ACBC s2, t 16 (prompt_diff.py, j3539):
- Rebuilt from the stored results, the request is identical.
- Rebuilt from re-solved results, one rendered line differs: the TRANSIENT line's "output peak-to-peak 351-401 us"
  shows "-" (no value) in the run and "0 mV" on replay.
- That diagnostic is not one of the 11 limits.
- The other 224 flags were not traced.

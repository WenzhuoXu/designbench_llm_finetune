# Published problems measured on our solvers: status at close, 2026-12-12

Order: coordinator, owner ruling of 12-12 midday. Benchmark repair is done only where it changes a method conclusion.
This page is written from files already on disk. No new solver calls were made for it.
- T1: AnalogGym, 13 amplifiers.
- T2: published airfoil problems P1, P2, P3.

Full records:
- `ANALOGGYM_FEASIBILITY_20261211.md` and `ANALOGGYM_EQ5_OBJECTIVE_20261212.md` (T1).
- `T2_PUBLISHED_PROBLEMS_20261212.md` (T2).

All three pages are beside this one.

**Compute at close.**
- The T2 relaunch jobs 786399 and 786438 were cancelled at 15:10 EST under the ruling.
- **Job 785456** held the P3 runs from NACA 0012, indices 1–4.
  - It was preempted at 15:27:33, after 8:00 of its 10 h limit.
  - Slurm requeued it. Its requeued start at 16:09 ran nothing: the job wrapper allows no restarts, so the job ended
    FAILED at 16:09:38.
  - First run on disk: 58 of its 64 runs finished. Six DE runs are unfinished, with their call logs:
    - M0.1 1e6, index 1: 16,400 calls.
    - 1e6, indices 2, 3, 4: 15,600, 13,800 and 12,800 calls.
    - 4e5, index 2: 10,600 calls.
    - 4e6, index 3: 7,200 calls.
  - Launcher log: `logs/s_p3_naca.log`, with a copy at `logs/s_p3_naca_run1_0727-1527.log`.
- Nothing of T1 or T2 is running.
- Cancelled before starting: the T1 solver revision (order of 07:20) and the TAP-2.5D task (order of 11:50).

## T1: AnalogGym amplifiers

**What is released.**
- **Repository** at commit 0a9d1390ad:
  - amplifier netlists and design-variable files;
  - the testbenches `TB_Amplifier_*.cir`;
  - the sky130 model zip;
  - the metric extraction `perf_extraction_amp.py`;
  - the RL environment.
- **Paper** arXiv 2409.08534v1:
  - Eq. 5: 11 limits;
  - Eq. 7: the variable box;
  - Table 6: per-circuit load and FOML + FOMS baseline;
  - Table 7: four Leung amplifiers at 100 pF, three methods each.
- **Coverage.** 14 vendored amplifiers have both a netlist and a Table 6 load: the 13 below plus Song_DACFC. Seven more
  ship incomplete:
  - Qu_LEC's netlist is 0 bytes.
  - Peng_TCFC and Tan_CLIA have no Table 6 load.
  - Four have variable files but no netlist.

**Solver of record.** `/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211/obj/sor.py`. It wraps `agfeas_eval.evaluate`
on the repository's benches, with ngspice 44.2 and sky130 tt. One call runs four decks: DC, AC, noise, and the
transient at a 2 ns step. Three of its readings are ours or come from the code as it stands:
- **Noise.** vn is the buffer's total output noise. This reading was set here, because the upstream extraction
  computes no noise.
- **Slew rate.** SR follows the extraction code's two-edge minimum. On the falling edge that rule lands on ngspice's
  duplicated breakpoint, so in practice SR is the rising-edge slope at the 0.4 V crossing.
- **Feasibility.** A call is feasible when it meets all 11 limits and has an objective.

**Whether the published values reproduce.**
- **Table 7.** As printed, none of the 12 rows meets Eq. 5. Ts is 3.6–39.4 µs against the < 1 µs limit. Our designs
  met all 11 limits on all four circuits, in attempt A and in attempt B.
- **Table 6.** The FOML + FOMS baselines are given at worst-case PVT under other limits (Ts 5 µs, vos 0.1 mV). They
  were not reproduced on the tt bench. The last column below shows scale only.
- **Paper protocol.** The paper averages 10 runs of 1,000 simulations. That protocol was not reproduced.

**Per circuit.**

Column groups:
- **Feasibility, A / B.** Limits met. A is Claude designing; its call count includes the exact re-solves. B is
  differential evolution with up to 10,000 calls.
- **Eq. 5 objective, FOML + FOMS.** The episode started from attempt A's design; on AZ and AZC that design itself
  started from B's best. The local finish is SLSQP with all 11 limits as constraints.
- **CPU-s/call.** Median over the circuit's episode and finish calls.

| Circuit | CL pF | Feasibility A (calls) | Feasibility B (first feasible call) | Episode calls | Episode best | Finished best | CPU-s/call | Finished / Table 6 sum |
|---|---|---|---|---|---|---|---|---|
| NMCF | 100 | 11/11 (6) | 11/11 (69) | 360 | 1,645 | 1,646 | 25.1 | 6.33 |
| NMCNR | 100 | 11/11 (14) | 11/11 (44) | 282 | 3,029 | 6,969 | 27.6 | 31.7 |
| DFCFC1 | 100 | 11/11 (11) | 11/11 (141) | 103 | 1,283 | 1,283 | 28.8 | 2.57 |
| DFCFC2 | 100 | 11/11 (16) | 11/11 (548) | 225 | 3,616 | 3,627 | 28.2 | 2.59 |
| RAFFC | 500 | 11/11 (10) | 11/11 (1,347) | 152 | 4,957 | 6,694 | 28.7 | 3.35 |
| SMC | 120 | 11/11 (14) | 11/11 (197) | 470 | 8,825 | 22,532 | 25.1 | 37.6 |
| AFFC | 120 | 11/11 (31) | 11/11 (5,657) | 356 | 3,869 | 18,081 | 29.7 | 13.9 |
| ACBC | 500 | 11/11 (18) | 11/11 (2,410) | 417 | 4,973 | 20,767 | 29.4 | 51.9 |
| IAC | 150 | 11/11 (6) | 11/11 (198) | 157 | 7,721 | 17,091 | 41.1 | 8.55 |
| PFC | 130 | 11/11 (10) | 11/11 (14) | 154 | 1,175 | 1,435 | 25.9 | 9.57 |
| CFCC | 500 | 11/11 (35) | 11/11 (2,517) | 171 | 11,429 | 13,385 | 25.8 | 2.23 |
| AZ | 15,000 | 11/11 (24) | 10/11, gain 96.7 dB | 301 | 165,244 | 306,744 | 23.6 | 3.05 |
| AZC | 18,000 | 11/11 (59) | 10/11, gain 88.3 dB | 160 | 134,170 | 134,310 | 30.2 | 2.07 |
| Song_DACFC | 800 | 10/11, gain 65.4 dB | 9/11 | – | – | – | – | – |

**Episode and finish cost.**
- Episodes: 3,308 calls, 25.7 CPU-h.
- Local finish: 23,479 calls, 185.3 CPU-h.

**Readings the gains rest on.**
- NMCNR, AFFC and PFC: the open-loop gain plateaus just above 0 dB before the crossing.
- IAC and AZC: the gain hovers just below 0 dB after the crossing.
- ACBC: one finite-difference step moves PM by up to 59.9°.
- These values are recorded as the solver of record defines them (EQ5 page, 4.5).

**Not done (T1).**
- The search on the Eq. 5 objective was not started. Two budgets were estimated on 72 cores:
  - (a) 30 runs × 2,500·D calls: 224,499 CPU-h.
  - (b) 800,000 calls per problem: 82,020 CPU-h.
- The solver revision to the published code was cancelled before it started. It covered the two-edge slew reading,
  the NaN-slew feasibility rule, the settling band, a rule for the transient step, and the four variable boxes.
- DACFC is unmet by both attempts. It is not shown infeasible.
- Not run: PVT corners, Monte Carlo, and the input-referred noise reading.
- The cost per call of the 1 µs-step feasibility bench is not on the pages.

## T2: published airfoil problems

**Solver of record.**
- Code: `/trace/scratch/biosimmlab/wxu2/dopt/t2pub_20261212/t2pub.py`.
- Solver: XFOIL 6.99, N-crit 9, free transition. One fresh process per call; failed points re-run once from a fresh
  boundary layer.
- Shapes:
  - P1 and P2: AeroSandbox Kulfan.
  - P3: pygeo CST, 7 free weights (u0–u3 and l1–l3), with l0 = −u0.
- Paneling: the search runs at 160 panels for P1 and P2 and at 284 for P3. The reading of record, "both", counts a
  design only when it is feasible at 160 and at 284.
- CD is read from XFOIL's 5-decimal print, so the objective moves in steps of 1e-5.

**What is released and whether it reproduces.**

| | P1 Daedalus six-point | P2 ShapeBench single point | P3 Adler, Gray, Martins (CMPLXFOIL bounds) |
|---|---|---|---|
| Released | AeroSandbox tutorial: the problem code (objective, constraints, 2× wiggliness) and DAE-11's Kulfan weights | statement (α 5°, Re 1e7, M 0.2, P1's constraints) and its XFOIL check ≈ 327; no shape printed | paper Fig. 3 values (read off the figure), Sec. 3.3 two optima at Re 1e6; CMPLXFOIL tutorial bounds and CST setup |
| Published value on our XFOIL (160 / 284) | DAE-11 0.010577 / 0.010543 against the tutorial's 0.010571: **reproduces**. DAE-11 breaks three of the published constraints (TE angle 4.6°, wiggliness 84× NACA 0012's, CM at CL 1.4) | not reproducible: no shape | no shape coordinates; only values compared (below) |
| Designer episode (calls) | 0.010699 / 0.010645, every constraint met at both (201) | L/D 349.97 / 343.90 (312), +7 % / +5 % over 327 | 4e5 0.00652, 8e5 0.00500, 1e6 0.00462, 2e6 0.00374, 4e6 0.00392, 8e6 0.00530, 1e7 0.00333, M0.1 0.00457 (96–312 each) |
| XFOIL CPU-s per call (search logs): median, mean | 0.19, 1.10 (6 points) | 0.04, 0.11 | 0.20, 0.75 |

**Search: DE and CMA-ES at library defaults.**
- Each run's budget is 2,500·D calls: P1 42,500, P2 45,000, P3 17,500.
- Runs start from NACA 0012 and from the episode end.

| | P1 | P2 | P3 (8 conditions) |
|---|---|---|---|
| Runs started | 4: index 0 of each start × algorithm | 60: indices 0–14 | 160: indices 0–4, 20 per condition |
| Finished | 0 | 58 | 104 (10–16 per condition) |
| Best, search paneling | partial runs at 160 panels: 0.010478 (NACA start, CMA, 8,600 calls); 0.010507 (episode start, CMA, 11,600 calls); 0.010556 (NACA start, DE, 5,200 calls); 0.010596 (episode start, DE, 17,400 calls) | 359.15 (finished; NACA start, CMA, index 1) | 4e5 0.00633, 8e5 0.00472, 1e6 0.00432, 2e6 0.00350, 4e6 0.00310, 8e6 0.00295, 1e7 0.00290, M0.1 0.00421 |
| Against the published value | 0.9 % below DAE-11 at 160; not solved at 284 | +9.8 % over 327 at 160 | Fig. 3: +0.5, +0.4, +0.5, 0.0, −12, −11, −17 %; at 1e6 −9.4 % against Sec. 3.3's 0.004766 |

**Search compute.** The CPU-hours below are XFOIL CPU from the per-call logs.
- Search: P1 13.2 CPU-h, P2 84.5, P3 469.4.
- Earlier runs that were cut: 8.5 CPU-h.
- Local finishes: P2 8.7, P3 1.5.

**End designs.** Only the bests at 09:30 were read. Those readings are in `s5/`; the final bests were not read.
- **P2, 359.04 / 350.86 (NACA start, CMA, index 10).**
  - Feasible at both panelings.
  - At their bound: wiggliness (1.992× NACA 0012's), TE angle, t(0.33), the LE condition and CM.
- **P2, partial run (NACA start, DE, index 7).**
  - Its design reads L/D 911 at 160 panels and 310.55 at 284. It is feasible at both.
  - At 160 panels the objective's single-point solve at α 5° gives CD 0.00135. A polar sweep through the same α
    gives 0.00400, and 0.00395 at α 4.5°.
  - Under "both" the worse value, 310.55, counts.
- **P3 at high Re (2e6, 4e6, 1e7).**
  - The LE-radius floor is at its bound.
  - The 1e7 design has t_max 0.164, and CD rises to 0.00613 at CL 0.6. Adler et al. call XFOIL optima at high Re
    impractically thick.
- **P3 at Re 4e5.** The area floor is at its bound.
- **Against the old in-house T2 statement.** It had only CL, maximum t/c and CM limits, all derived from the start
  design. None of the published constraints above that bind was in it.

**Not done (T2).**
- **P1 search.**
  - 56 of the 60 runs at indices 0–14 were not started.
  - The four that started stopped at 5,200–17,400 of 42,500 calls.
  - No P1 search design was solved at 284 panels.
- **P2 search.**
  - Two runs are unfinished.
  - The 58 finished end designs were not solved at 284 panels, so they are not ranked under "both".
- **P3 search.**
  - 56 runs are unfinished, their logs on disk.
  - Indices 5–14 were not started.
- **Step 5** (end-design readings) was not done on the final bests or on P1.
- **Step 6** (local-finish analysis) was done only in a 6-run pass at 08:49. What else is on record about the finishes:
  - They changed the objective in 13 of 58 P2 runs and in 0–6 runs per P3 condition.
  - In that pass's P3 neighbourhood probes, the median change is 0, consistent with the 1e-5 CD print step.
- **Physical section or solver artefact** is not stated for the final bests.

# T2pub family: published airfoil drag problem over its Reynolds range, 2026-12-13

## Results

- **Records.** All 60 instances (10 held-out, 50 train) carry design0, `ordinary` and `better` in the fields the
  scorer reads, `witnesses_private.{ordinary,better}.objective`. They were written at the 12:00 cut on 12-13.
- **better against ordinary.** better is below ordinary on all 60.
  - better/ordinary is 0.55–0.80 on held-out and 0.55–0.82 on train.
  - On held-out it is 0.80 at the lowest Re (4.83e5) and 0.55–0.56 at the two highest (6.34e6, 8.74e6).
- **design0.** design0 has no value under the reading of record on 6 instances: held-out T2pub_15 and train T2pub_05,
  14, 22, 43 and 48. On each, XFOIL did not converge at CL 0.5 at one of the two panelings (table in §4 and §5).
- **Label runs.** 300 runs, of which 189 finished their 17,500 calls by the cut.
  - better comes from a CMA run on all 60 instances.
  - On 7 of them it comes from a run still unfinished at the cut: held-out T2pub_33 and train T2pub_29, 31, 34, 35, 36
    and 48.
  - Finished runs within 1 % of better, held-out: CMA 30 of 31, DE 0 of 35. Train: CMA 58 of 60, DE 6 of 63.
- **Cost.** 1.06 CPU-s per call, weighted by calls, over 4,311,860 label calls, or 42 CPU-s per 40-call episode. The
  per-instance median is 0.18–0.67 CPU-s per call.

## 1. Which published form, and why

- **Choice: P3 only.** Adler, Gray and Martins: min CD at CL 0.5, M 0.3, with the CMPLXFOIL tutorial bounds. It
  publishes a condition range, Re 4e5–1e7, so 60 distinct instances fit inside it at about 1 CPU-s per call.
- **Why not P2.** P2 (ShapeBench, Re 1e7, M 0.2, α 5°) publishes one condition only, so varying the condition would
  leave the source's range. P1 (Daedalus) is one fixed six-point condition set, and its published shape breaks three of
  its own constraints.

## 2. Instances

**Problem, as published.**

- **Objective.** Min CD at CL 0.5, M 0.3, N-crit 9, free transition, ITER 100, XFOIL 6.99.
- **Shape.** pygeo DVGeometryCST, 4 weights per side, l0 = −u0, TE ±0.00126.
- **Variables.** u0..u3 in [−0.1, 0.5]; l1..l3 in [−0.5, 0.1].
- **Constraints.**
  - thickness ≥ 0.25 × NACA 0012's at 100 stations;
  - area ≥ 0.85 × NACA 0012's;
  - LE radius ≥ 0.85 × NACA 0012's;
  - α in [−10°, 10°].
- **Not added.** No limit, bound or tolerance of our own.

**Condition.**

- **Rule.** Re is the centre of cell k of 60 equal log10 cells over [4e5, 1e7] (Adler's sweep), at 3 significant
  figures. Only Re varies.
- **Held-out.** The cells with k mod 6 = 3: 10 held-out and 50 train. Every held-out Re lies strictly between two
  train cells, so no held-out condition equals a train condition.

**Reading of record.** XFOIL at 284 panels, then at 160 panels if 284 converged.

- A design is feasible only if it is feasible at both.
- Its value is the worse (larger) CD of the two.

**design0.** NACA 0012, the source's start: the least-squares CST fit to the analytic section, whose TE matches the
file's.

## 3. Labels

### ordinary

**Rule.** v4.1 keeps v4's ordinary witness (`dopt/families/REPORT.md`, "Problem set v4.1"). The v4 T2 rule is
`t2_airfoil/env.py` `naca_reference`: the best feasible NACA 4-digit section on the catalogue grid, m 0–6 % and
p 0.3/0.4/0.5 (p 0.4 at m = 0).

**Thickness.** v4 set the thickness at the brief's t_min + 0.005. P3 has no t_min, so it is the thinnest whole-percent
thickness that meets the published LE-radius floor: 12 %. At 11 % the LE radius is 0.84 × NACA 0012's.

**Fit.** The section enters the CST space through a joint least-squares fit with l0 = −u0. Points with x outside [0, 1]
are dropped.

### better

**Rule.** The best feasible design known from DE and CMA runs (`t2pubfam_search.py`, the T2 published search, no
finish):

- **Runs.** DE best1bin (popsize 1) and CMA IPOP (σ 0.18).
- **Budget.** 2,500·D = 17,500 calls per run, each from NACA 0012.
- **Order.** Held-out instances first, then train, in that priority within the trace allocation until 12:00 on 12-13.

**Candidates.** Each finished run's end design, and each run's best-so-far at the cut. Each candidate is re-solved at
both panelings, and the label is the best one feasible under the reading of record.

**Run counts.**

| Split | Runs per instance | Runs | Finished at 17,500 calls | Unfinished at the cut |
|---|---|---|---|---|
| held-out | 10 (5 CMA, 5 DE) | 100 | 66 | 34 |
| train | 4 (2 CMA, 2 DE) | 200 | 123 | 77 |

- **Unfinished runs.** An unfinished run enters with the best in its last progress file. The file is written every 200
  calls, so a run's calls since its last write are not counted.
- **Re-solve.** Every candidate that became the label re-solved to its logged value. No candidate was dropped for
  being infeasible on re-solve.

## 4. Held-out problems

**Columns.**

- design0 and ordinary are read under the reading of record.
- "within 1 %" counts finished runs whose end value is within 1 % of better.
- CPU-s per call is over every label-search call on the instance; the 40-call episode is 40 × mean.

| Problem | Re | design0 CD | ordinary CD | better CD | better from | finished / runs (CMA, DE) | finished within 1 % of better | finished-run ends: min – max | CPU-s per call mean / median / p90 | CPU-s per 40-call episode |
|---|---|---|---|---|---|---|---|---|---|---|
| T2pub_03 | 4.83e+05 | 0.00962 | 0.00726 | 0.00582 | cma_00 | 7 / 10 (4, 3) | 4 of 7 | 0.00582 – 0.00636 | 1.04 / 0.31 / 0.76 | 41 |
| T2pub_09 | 6.66e+05 | 0.00891 | 0.00662 | 0.00509 | cma_00 | 9 / 10 (4, 5) | 4 of 9 | 0.00509 – 0.00547 | 1.04 / 0.33 / 1.21 | 42 |
| T2pub_15 | 9.19e+05 | none: 160 not converged (284: 0.00826) | 0.00608 | 0.00447 | cma_00 | 5 / 10 (4, 1) | 4 of 5 | 0.00447 – 0.00455 | 1.26 / 0.32 / 1.70 | 51 |
| T2pub_21 | 1.27e+06 | 0.00766 | 0.00572 | 0.00399 | cma_00 | 7 / 10 (3, 4) | 3 of 7 | 0.00399 – 0.00411 | 1.12 / 0.32 / 1.34 | 45 |
| T2pub_27 | 1.75e+06 | 0.00716 | 0.00551 | 0.00363 | cma_00 | 7 / 10 (3, 4) | 3 of 7 | 0.00363 – 0.00435 | 1.23 / 0.29 / 1.49 | 49 |
| T2pub_33 | 2.41e+06 | 0.00678 | 0.00537 | 0.00333 | cma_00 (unfinished, 17,000 calls) | 5 / 10 (1, 4) | 1 of 5 | 0.00333 – 0.00363 | 1.40 / 0.26 / 1.77 | 56 |
| T2pub_39 | 3.33e+06 | 0.00651 | 0.00514 | 0.00316 | cma_00 | 5 / 10 (2, 3) | 2 of 5 | 0.00316 – 0.00334 | 1.18 / 0.28 / 1.58 | 47 |
| T2pub_45 | 4.59e+06 | 0.00630 | 0.00515 | 0.00301 | cma_00 | 6 / 10 (3, 3) | 3 of 6 | 0.00301 – 0.00366 | 1.08 / 0.24 / 1.33 | 43 |
| T2pub_51 | 6.34e+06 | 0.00614 | 0.00529 | 0.00292 | cma_00 | 6 / 10 (3, 3) | 2 of 6 | 0.00292 – 0.00336 | 0.93 / 0.23 / 0.74 | 37 |
| T2pub_57 | 8.74e+06 | 0.00602 | 0.00527 | 0.00293 | cma_00 | 9 / 10 (4, 5) | 4 of 9 | 0.00293 – 0.00356 | 0.62 / 0.22 / 0.36 | 25 |

**Where runs disagree.**

- **CMA against DE.** Every finished CMA run ends within 1 % of better except T2pub_51 cma_01 (+14.0 %). No finished
  DE run does: DE ends +1.0 % to +21.6 % above better.
- **Per problem.** Each line lists the finished runs more than 1 % above better, then the runs still unfinished at the
  cut, with their best and their call count at the cut.
  - T2pub_03: de_02 0.00590 (+1.4 %), de_00 0.00592 (+1.7 %), de_01 0.00636 (+9.3 %). Unfinished: cma_04 0.00583 at
    10,000 calls, de_04 0.00597 at 16,800, de_03 0.00624 at 13,800.
  - T2pub_09: de_03 0.00515 (+1.2 %), de_00 0.00517 (+1.6 %), de_04 0.00517 (+1.6 %), de_02 0.00534 (+4.9 %), de_01
    0.00547 (+7.5 %). Unfinished: cma_04 0.00509 at 14,600.
  - T2pub_15: de_02 0.00455 (+1.8 %). Unfinished: cma_04 0.00447 at 12,200, de_00 0.00456 at 15,800, de_01 0.00462 at
    6,800, de_03 0.00466 at 13,800, de_04 0.00475 at 15,600.
  - T2pub_21: de_02 0.00403 (+1.0 %), de_04 0.00403 (+1.0 %), de_00 0.00406 (+1.8 %), de_01 0.00411 (+3.0 %).
    Unfinished: cma_03 0.00399 at 16,200, cma_04 0.00399 at 9,800, de_03 0.00437 at 8,000.
  - T2pub_27: de_01 0.00374 (+3.0 %), de_00 0.00383 (+5.5 %), de_03 0.00396 (+9.1 %), de_04 0.00435 (+19.8 %).
    Unfinished: cma_03 0.00363 at 12,000, cma_04 0.00363 at 8,400, de_02 0.00370 at 16,400.
  - T2pub_33: de_02 0.00338 (+1.5 %), de_03 0.00354 (+6.3 %), de_04 0.00357 (+7.2 %), de_00 0.00363 (+9.0 %).
    Unfinished: cma_00 0.00333 at 17,000 (the label), cma_01 0.00333 at 15,400, cma_03 0.00333 at 14,000, cma_04
    0.00334 at 6,800, de_01 0.00351 at 5,000.
  - T2pub_39: de_02 0.00320 (+1.3 %), de_00 0.00333 (+5.4 %), de_01 0.00334 (+5.7 %). Unfinished: cma_01 0.00316 at
    17,200, cma_03 0.00316 at 12,800, cma_04 0.00323 at 12,200, de_03 0.00328 at 7,600, de_04 0.00338 at 11,400.
  - T2pub_45: de_01 0.00319 (+6.0 %), de_00 0.00346 (+15.0 %), de_03 0.00366 (+21.6 %). Unfinished: cma_03 0.00301 at
    15,400, cma_04 0.00302 at 9,000, de_02 0.00314 at 5,600, de_04 0.00353 at 10,400.
  - T2pub_51: de_02 0.00304 (+4.1 %), de_03 0.00319 (+9.2 %), cma_01 0.00333 (+14.0 %), de_00 0.00336 (+15.1 %).
    Unfinished: cma_04 0.00292 at 10,200, cma_03 0.00298 at 10,600, de_04 0.00301 at 15,200, de_01 0.00309 at 17,200.
  - T2pub_57: de_04 0.00304 (+3.8 %), de_01 0.00307 (+4.8 %), de_02 0.00329 (+12.3 %), de_00 0.00332 (+13.3 %), de_03
    0.00356 (+21.5 %). Unfinished: cma_04 0.00330 at 9,600.

## 5. Train problems

The columns are as in §4.

| Problem | Re | design0 CD | ordinary CD | better CD | better from | finished / runs (CMA, DE) | finished within 1 % of better | finished-run ends: min – max | CPU-s per call mean / median / p90 | CPU-s per 40-call episode |
|---|---|---|---|---|---|---|---|---|---|---|
| T2pub_00 | 4.11e+05 | 0.01000 | 0.00761 | 0.00625 | cma_00 | 2 / 4 (1, 1) | 2 of 2 | 0.00625 – 0.00627 | 0.91 / 0.32 / 1.21 | 36 |
| T2pub_01 | 4.34e+05 | 0.00987 | 0.00748 | 0.00610 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00610 – 0.00617 | 0.86 / 0.30 / 0.65 | 34 |
| T2pub_02 | 4.57e+05 | 0.00975 | 0.00737 | 0.00596 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00596 – 0.00604 | 1.00 / 0.32 / 0.65 | 40 |
| T2pub_04 | 5.09e+05 | 0.00951 | 0.00717 | 0.00570 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00570 – 0.00576 | 0.99 / 0.35 / 0.57 | 40 |
| T2pub_05 | 5.37e+05 | none: 284 not converged | 0.00708 | 0.00557 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00557 – 0.00563 | 1.06 / 0.33 / 0.79 | 42 |
| T2pub_06 | 5.67e+05 | 0.00926 | 0.00696 | 0.00545 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00545 – 0.00557 | 1.28 / 0.32 / 5.08 | 51 |
| T2pub_07 | 5.98e+05 | 0.00914 | 0.00684 | 0.00533 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00533 – 0.00547 | 0.73 / 0.29 / 0.47 | 29 |
| T2pub_08 | 6.31e+05 | 0.00902 | 0.00673 | 0.00521 | cma_00 | 2 / 4 (1, 1) | 2 of 2 | 0.00521 – 0.00525 | 1.02 / 0.27 / 0.75 | 41 |
| T2pub_10 | 7.03e+05 | 0.00880 | 0.00652 | 0.00498 | cma_00 | 3 / 4 (2, 1) | 2 of 3 | 0.00498 – 0.00539 | 1.47 / 0.30 / 6.22 | 59 |
| T2pub_11 | 7.41e+05 | 0.00869 | 0.00642 | 0.00487 | cma_00 | 3 / 4 (2, 1) | 2 of 3 | 0.00487 – 0.00511 | 1.21 / 0.37 / 1.62 | 49 |
| T2pub_12 | 7.82e+05 | 0.00858 | 0.00633 | 0.00476 | cma_00 | 3 / 4 (2, 1) | 2 of 3 | 0.00476 – 0.00500 | 1.08 / 0.29 / 0.90 | 43 |
| T2pub_13 | 8.25e+05 | 0.00847 | 0.00624 | 0.00466 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00466 – 0.00472 | 1.13 / 0.36 / 1.04 | 45 |
| T2pub_14 | 8.71e+05 | none: 284 not converged | 0.00617 | 0.00456 | cma_00 | 3 / 4 (2, 1) | 3 of 3 | 0.00456 – 0.00460 | 1.27 / 0.39 / 1.33 | 51 |
| T2pub_16 | 9.69e+05 | 0.00816 | 0.00629 | 0.00437 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00437 – 0.00461 | 1.27 / 0.30 / 1.47 | 51 |
| T2pub_17 | 1.02e+06 | 0.00806 | 0.00595 | 0.00429 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00429 – 0.00438 | 1.28 / 0.36 / 1.30 | 51 |
| T2pub_18 | 1.08e+06 | 0.00796 | 0.00589 | 0.00420 | cma_00 | 3 / 4 (1, 2) | 1 of 3 | 0.00420 – 0.00441 | 0.99 / 0.31 / 1.19 | 40 |
| T2pub_19 | 1.14e+06 | 0.00786 | 0.00583 | 0.00413 | cma_00 | 2 / 4 (1, 1) | 2 of 2 | 0.00413 – 0.00416 | 1.11 / 0.29 / 1.19 | 44 |
| T2pub_20 | 1.20e+06 | 0.00776 | 0.00578 | 0.00406 | cma_00 | 3 / 4 (1, 2) | 1 of 3 | 0.00406 – 0.00423 | 0.88 / 0.27 / 1.00 | 35 |
| T2pub_22 | 1.34e+06 | none: 284 not converged | 0.00568 | 0.00392 | cma_00 | 1 / 4 (1, 0) | 1 of 1 | 0.00392 – 0.00392 | 2.09 / 0.41 / 11.22 | 84 |
| T2pub_23 | 1.41e+06 | 0.00748 | 0.00564 | 0.00386 | cma_00 | 3 / 4 (1, 2) | 1 of 3 | 0.00386 – 0.00470 | 0.91 / 0.26 / 1.08 | 36 |
| T2pub_24 | 1.49e+06 | 0.00740 | 0.00560 | 0.00380 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00380 – 0.00387 | 1.45 / 0.34 / 1.75 | 58 |
| T2pub_25 | 1.57e+06 | 0.00732 | 0.00557 | 0.00374 | cma_00 | 1 / 4 (1, 0) | 1 of 1 | 0.00374 – 0.00374 | 1.42 / 0.26 / 1.76 | 57 |
| T2pub_26 | 1.66e+06 | 0.00723 | 0.00553 | 0.00368 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00368 – 0.00372 | 1.22 / 0.27 / 1.51 | 49 |
| T2pub_28 | 1.85e+06 | 0.00709 | 0.00546 | 0.00357 | cma_00 | 3 / 4 (1, 2) | 2 of 3 | 0.00357 – 0.00389 | 1.10 / 0.26 / 1.45 | 44 |
| T2pub_29 | 1.95e+06 | 0.00702 | 0.00542 | 0.00352 | cma_00 (unfinished, 17,200 calls) | 1 / 4 (0, 1) | 0 of 1 | 0.00360 – 0.00360 | 1.37 / 0.26 / 1.72 | 55 |
| T2pub_30 | 2.05e+06 | 0.00696 | 0.00538 | 0.00348 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00348 – 0.00361 | 1.18 / 0.29 / 1.50 | 47 |
| T2pub_31 | 2.17e+06 | 0.00690 | 0.00534 | 0.00342 | cma_00 (unfinished, 13,000 calls) | 0 / 4 (0, 0) | 0 of 0 | – | 2.06 / 0.67 / 11.06 | 82 |
| T2pub_32 | 2.29e+06 | 0.00683 | 0.00530 | 0.00338 | cma_00 | 1 / 4 (1, 0) | 1 of 1 | 0.00338 – 0.00338 | 1.88 / 0.52 / 6.84 | 75 |
| T2pub_34 | 2.55e+06 | 0.00673 | 0.00524 | 0.00329 | cma_00 (unfinished, 16,800 calls) | 1 / 4 (0, 1) | 0 of 1 | 0.00345 – 0.00345 | 1.24 / 0.24 / 1.62 | 49 |
| T2pub_35 | 2.69e+06 | 0.00668 | 0.00528 | 0.00325 | cma_00 (unfinished, 15,800 calls) | 1 / 4 (0, 1) | 0 of 1 | 0.00341 – 0.00341 | 1.26 / 0.28 / 1.64 | 50 |
| T2pub_36 | 2.83e+06 | 0.00663 | 0.00520 | 0.00323 | cma_00 (unfinished, 12,800 calls) | 0 / 4 (0, 0) | 0 of 0 | – | 2.19 / 0.28 / 11.29 | 87 |
| T2pub_37 | 2.99e+06 | 0.00659 | 0.00518 | 0.00320 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00320 – 0.00362 | 0.93 / 0.30 / 0.99 | 37 |
| T2pub_38 | 3.16e+06 | 0.00655 | 0.00517 | 0.00318 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00318 – 0.00345 | 1.60 / 0.43 / 1.76 | 64 |
| T2pub_40 | 3.51e+06 | 0.00647 | 0.00513 | 0.00318 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00318 – 0.00337 | 0.99 / 0.22 / 1.19 | 40 |
| T2pub_41 | 3.71e+06 | 0.00643 | 0.00511 | 0.00316 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00316 – 0.00337 | 0.82 / 0.21 / 0.92 | 33 |
| T2pub_42 | 3.91e+06 | 0.00640 | 0.00510 | 0.00312 | cma_00 | 2 / 4 (1, 1) | 1 of 2 | 0.00312 – 0.00359 | 0.78 / 0.22 / 0.60 | 31 |
| T2pub_43 | 4.13e+06 | none: 284 not converged | 0.00510 | 0.00308 | cma_00 | 4 / 4 (2, 2) | 2 of 4 | 0.00308 – 0.00364 | 0.72 / 0.22 / 0.53 | 29 |
| T2pub_44 | 4.35e+06 | 0.00633 | 0.00512 | 0.00305 | cma_00 | 4 / 4 (2, 2) | 2 of 4 | 0.00305 – 0.00355 | 0.81 / 0.22 / 1.06 | 33 |
| T2pub_46 | 4.85e+06 | 0.00628 | 0.00520 | 0.00298 | cma_00 | 4 / 4 (2, 2) | 2 of 4 | 0.00298 – 0.00321 | 0.86 / 0.21 / 0.88 | 34 |
| T2pub_47 | 5.11e+06 | 0.00625 | 0.00531 | 0.00296 | cma_00 | 3 / 4 (1, 2) | 1 of 3 | 0.00296 – 0.00333 | 0.90 / 0.19 / 1.17 | 36 |
| T2pub_48 | 5.40e+06 | none: 160 not converged (284: 0.00622) | 0.00530 | 0.00294 | cma_00 (unfinished, 17,000 calls) | 3 / 4 (1, 2) | 1 of 3 | 0.00294 – 0.00332 | 1.00 / 0.21 / 1.42 | 40 |
| T2pub_49 | 5.69e+06 | 0.00619 | 0.00530 | 0.00293 | cma_01 | 3 / 4 (1, 2) | 1 of 3 | 0.00293 – 0.00375 | 1.17 / 0.20 / 5.55 | 47 |
| T2pub_50 | 6.01e+06 | 0.00617 | 0.00529 | 0.00292 | cma_01 | 4 / 4 (2, 2) | 1 of 4 | 0.00292 – 0.00333 | 0.90 / 0.26 / 1.09 | 36 |
| T2pub_52 | 6.69e+06 | 0.00612 | 0.00529 | 0.00293 | cma_01 | 4 / 4 (2, 2) | 1 of 4 | 0.00293 – 0.00337 | 0.76 / 0.23 / 0.75 | 31 |
| T2pub_53 | 7.06e+06 | 0.00610 | 0.00529 | 0.00294 | cma_01 | 4 / 4 (2, 2) | 2 of 4 | 0.00294 – 0.00335 | 0.71 / 0.20 / 0.58 | 28 |
| T2pub_54 | 7.44e+06 | 0.00608 | 0.00530 | 0.00295 | cma_00 | 4 / 4 (2, 2) | 2 of 4 | 0.00295 – 0.00337 | 0.58 / 0.18 / 0.25 | 23 |
| T2pub_55 | 7.86e+06 | 0.00605 | 0.00530 | 0.00295 | cma_00 | 4 / 4 (2, 2) | 3 of 4 | 0.00295 – 0.00332 | 0.86 / 0.23 / 0.84 | 35 |
| T2pub_56 | 8.29e+06 | 0.00603 | 0.00532 | 0.00294 | cma_00 | 4 / 4 (2, 2) | 2 of 4 | 0.00294 – 0.00332 | 0.53 / 0.19 / 0.25 | 21 |
| T2pub_58 | 9.23e+06 | 0.00600 | 0.00524 | 0.00292 | cma_00 | 4 / 4 (2, 2) | 2 of 4 | 0.00292 – 0.00310 | 0.69 / 0.19 / 0.45 | 27 |
| T2pub_59 | 9.74e+06 | 0.00597 | 0.00525 | 0.00291 | cma_00 | 4 / 4 (2, 2) | 2 of 4 | 0.00291 – 0.00332 | 0.55 / 0.19 / 0.27 | 22 |

**Where runs disagree.**

- **CMA against DE.** Every finished CMA run ends within 1 % of better except T2pub_50 cma_00 (+14.0 %) and T2pub_52
  cma_00 (+8.2 %).
- **Per problem.** The format is as in §4: finished runs more than 1 % above better, then the runs unfinished at the
  cut with their best and call count. On T2pub_43, 44, 46, 50, 52–56, 58 and 59 every run finished.
  - T2pub_00: none. Unfinished: cma_01 0.00626 at 7,600, de_01 0.00671 at 6,400.
  - T2pub_01: de_00 0.00617 (+1.1 %). Unfinished: cma_01 0.00610 at 9,800, de_01 0.00614 at 6,800.
  - T2pub_02: de_00 0.00604 (+1.3 %). Unfinished: cma_01 0.00597 at 7,200, de_01 0.00609 at 8,600.
  - T2pub_04: de_00 0.00576 (+1.1 %). Unfinished: cma_01 0.00570 at 6,200, de_01 0.00581 at 11,000.
  - T2pub_05: de_00 0.00563 (+1.1 %). Unfinished: cma_01 0.00557 at 6,000, de_01 0.00568 at 4,000.
  - T2pub_06: de_00 0.00557 (+2.2 %). Unfinished: cma_01 0.00545 at 5,200, de_01 0.00563 at 1,600.
  - T2pub_07: de_00 0.00547 (+2.6 %). Unfinished: cma_01 0.00533 at 4,800, de_01 0.00543 at 10,400.
  - T2pub_08: none. Unfinished: cma_01 0.00521 at 4,200, de_01 0.00542 at 2,200.
  - T2pub_10: de_01 0.00539 (+8.2 %). Unfinished: de_00 0.00534 at 6,200.
  - T2pub_11: de_00 0.00511 (+4.9 %). Unfinished: de_01 0.00498 at 17,200.
  - T2pub_12: de_01 0.00500 (+5.0 %). Unfinished: de_00 0.00504 at 14,800.
  - T2pub_13: de_00 0.00472 (+1.3 %). Unfinished: cma_01 0.00466 at 14,400, de_01 0.00471 at 10,800.
  - T2pub_14: none. Unfinished: de_00 0.00538 at 5,000.
  - T2pub_16: de_00 0.00461 (+5.5 %). Unfinished: cma_01 0.00438 at 13,200, de_01 0.00533 at 4,200.
  - T2pub_17: de_00 0.00438 (+2.1 %). Unfinished: cma_01 0.00429 at 12,800, de_01 0.00462 at 2,400.
  - T2pub_18: de_01 0.00436 (+3.8 %), de_00 0.00441 (+5.0 %). Unfinished: cma_01 0.00420 at 12,600.
  - T2pub_19: none. Unfinished: cma_01 0.00413 at 11,400, de_01 0.00451 at 2,600.
  - T2pub_20: de_01 0.00421 (+3.7 %), de_00 0.00423 (+4.2 %). Unfinished: cma_01 0.00406 at 10,000.
  - T2pub_22: none. Unfinished: cma_01 0.00392 at 9,600, de_00 0.00404 at 8,000, de_01 0.00428 at 3,000.
  - T2pub_23: de_01 0.00404 (+4.7 %), de_00 0.00470 (+21.8 %). Unfinished: cma_01 0.00386 at 8,600.
  - T2pub_24: de_00 0.00387 (+1.8 %). Unfinished: cma_01 0.00380 at 7,800, de_01 0.00408 at 2,400.
  - T2pub_25: none. Unfinished: cma_01 0.00374 at 7,400, de_00 0.00379 at 13,600, de_01 0.00401 at 17,000.
  - T2pub_26: de_00 0.00372 (+1.1 %). Unfinished: cma_01 0.00368 at 7,000, de_01 0.00414 at 4,600.
  - T2pub_28: de_00 0.00389 (+9.0 %). Unfinished: cma_01 0.00357 at 7,200.
  - T2pub_29: de_00 0.00360 (+2.3 %). Unfinished: cma_00 0.00352 at 17,200 (the label), cma_01 0.00352 at 7,400, de_01
    0.00362 at 3,200.
  - T2pub_30: de_00 0.00361 (+3.7 %). Unfinished: cma_01 0.00349 at 5,800, de_01 0.00378 at 4,000.
  - T2pub_31: none finished. Unfinished: cma_00 0.00342 at 13,000 (the label), cma_01 0.00343 at 5,400, de_01 0.00347
    at 3,200, de_00 0.00352 at 14,600.
  - T2pub_32: none. Unfinished: cma_01 0.00339 at 3,200, de_01 0.00349 at 4,800, de_00 0.00401 at 11,800.
  - T2pub_34: de_00 0.00345 (+4.9 %). Unfinished: cma_00 0.00329 at 16,800 (the label), cma_01 0.00330 at 4,200, de_01
    0.00342 at 4,400.
  - T2pub_35: de_00 0.00341 (+4.9 %). Unfinished: cma_00 0.00325 at 15,800 (the label), cma_01 0.00326 at 3,000, de_01
    0.00335 at 7,200.
  - T2pub_36: none finished. Unfinished: cma_00 0.00323 at 12,800 (the label), cma_01 0.00326 at 2,400, de_00 0.00344
    at 5,200, de_01 0.00347 at 9,000.
  - T2pub_37: de_00 0.00362 (+13.1 %). Unfinished: cma_01 0.00323 at 2,400, de_01 0.00332 at 8,800.
  - T2pub_38: de_00 0.00345 (+8.5 %). Unfinished: cma_01 0.00328 at 3,400, de_01 0.00328 at 2,200.
  - T2pub_40: de_00 0.00337 (+6.0 %). Unfinished: cma_01 0.00319 at 2,600, de_01 0.00331 at 2,400.
  - T2pub_41: de_00 0.00337 (+6.6 %). Unfinished: cma_01 0.00326 at 1,400, de_01 0.00332 at 3,800.
  - T2pub_42: de_00 0.00359 (+15.1 %). Unfinished: cma_01 0.00314 at 1,600, de_01 0.00362 at 1,800.
  - T2pub_43: de_01 0.00357 (+15.9 %), de_00 0.00364 (+18.2 %).
  - T2pub_44: de_01 0.00312 (+2.3 %), de_00 0.00355 (+16.4 %).
  - T2pub_46: de_01 0.00319 (+7.0 %), de_00 0.00321 (+7.7 %).
  - T2pub_47: de_00 0.00310 (+4.7 %), de_01 0.00333 (+12.5 %). Unfinished: cma_01 0.00296 at 15,400.
  - T2pub_48: de_01 0.00312 (+6.1 %), de_00 0.00332 (+12.9 %). Unfinished: cma_00 0.00294 at 17,000 (the label).
  - T2pub_49: de_00 0.00319 (+8.9 %), de_01 0.00375 (+28.0 %). Unfinished: cma_00 0.00334 at 9,200.
  - T2pub_50: de_00 0.00328 (+12.3 %), de_01 0.00329 (+12.7 %), cma_00 0.00333 (+14.0 %).
  - T2pub_52: cma_00 0.00317 (+8.2 %), de_01 0.00332 (+13.3 %), de_00 0.00337 (+15.0 %).
  - T2pub_53: de_01 0.00311 (+5.8 %), de_00 0.00335 (+13.9 %).
  - T2pub_54: de_00 0.00303 (+2.7 %), de_01 0.00337 (+14.2 %).
  - T2pub_55: de_01 0.00332 (+12.5 %).
  - T2pub_56: de_01 0.00298 (+1.4 %), de_00 0.00332 (+12.9 %).
  - T2pub_58: de_01 0.00303 (+3.8 %), de_00 0.00310 (+6.2 %).
  - T2pub_59: de_00 0.00295 (+1.4 %), de_01 0.00332 (+14.1 %).

## 6. Cost per call

**Measure.** The XFOIL child-process CPU seconds of one call, user plus system time from `getrusage`. It covers both
panelings and any retry passes, and each run's calls file logs it.

| Scope | Calls | CPU-s per call, mean | CPU-s per 40-call episode |
|---|---|---|---|
| all 60 instances | 4,311,860 | 1.06 | 42 |
| held-out | 1,570,800 | 1.08 | 43 |
| train | 2,741,060 | 1.05 | 42 |

**Per instance.**

| Split | Mean per call | Median per call | p90 per call | 40-call episode |
|---|---|---|---|---|
| held-out | 0.62–1.40 | 0.22–0.33 | 0.36–1.77 | 25–56 |
| train | 0.53–2.19 | 0.18–0.67 | 0.25–11.3 | 21–87 |

**Tail.** The mean sits above the median because of a tail of slow calls. p90 exceeds 5 CPU-s on T2pub_06, 10, 22,
31, 32, 36 and 49.

## 7. Module

- **Code.** `dopt/families/t2pub_airfoil/env.py`, registry `T2pub_airfoil`, alias `T2pub`. It replaces `T2_airfoil`
  and uses the same `FamilyEnv` interface.
- **Verbs.** SET_WEIGHT, MOVE_CP, SCALE_THICKNESS, SET_CAMBER and SET_LE_RADIUS. A value outside the published box is
  refused.
- **Solve and reading.** `_solve` runs 284 panels, then 160. The reading shows both panelings, the Cp at 284, and the
  constraints with their margins.
- **Port check.** NACA 0012 at Re 1e7 and 4e5 gives CD identical to the solver of record `t2pub.py` at both panelings.

## 8. Files and compute

**Records.** On trace in `/trace/scratch/biosimmlab/wxu2/dopt/data/families/t2pub_v1/`:

- `heldout.jsonl`: md5 d74694f2d9a4860b7d93d4d8d2d93956, written 12-13 12:02.
- `train.jsonl`: md5 55508fbcfba244aa83ba6778cdad59a4, written 12-13 12:03.
- **Before the labels.** `heldout.precut.jsonl` and `train.precut.jsonl`, both from 12-12 23:04.

**Label runs.** `/trace/scratch/biosimmlab/wxu2/dopt/t2pubfam_20261213/srch/T2pub_NN/`. Each run has three files:
`*.calls.jsonl` (one line per call, with its CPU-s), `*.progress.json` (every 200 calls) and an end `*.json` if it
finished.

**Table and code.**

- **Table.** `table.json` and `page_tables.md` in the same directory.
- **Label scripts.** `write_labels.py` writes better into the records and the table; `page_tables.py` renders the
  tables; `d0_fail.py` lists the design0 failures; `cut_labels.sh` runs these steps.
- **Search and records.** `t2pubfam_search.py`, `label_launch.py`, `build_records.py` and `t2pub_rec.py`.
- **Local copies.** `t2pub_build/`.

**Compute.** All on trace, account biosimmlab, partition `batch`, QOS normal:

- Jobs 787019, 787020 and 787021 with 64, 64 and 32 CPUs, 160 in all. They ran from 12-12 22:53 to the cut, when they
  were cancelled at 12:01: 13.1 h, 2,100 core-hours.
- The label write was job 787723: 4 CPUs, 1.5 min.

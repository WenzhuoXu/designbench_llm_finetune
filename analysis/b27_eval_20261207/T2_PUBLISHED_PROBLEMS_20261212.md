# T2 published low-speed airfoil problems on our XFOIL, 2026-12-12

Order: coordinator, 12-12 00:30, six steps. Method and data only. Logs: trace
`/trace/scratch/biosimmlab/wxu2/dopt/t2pub_20261212/` (file names below are relative to it).

## Results

This page closed at step 4 under the owner ruling of 12-12 midday: no further search runs and no step-5 reading of
searched shapes. Sections 1–3 are complete. The search state at close, the end-design readings that were made, and
what is not done are in `T2_T1_PUBLISHED_STATUS_20261212.md`, beside this page. In short:
- **P1.** DAE-11 reproduces on our XFOIL (0.010577 / 0.010543 against 0.010571), but it breaks three published
  constraints. The designer episode meets every constraint at 0.010699 / 0.010645. Four partial searches reach
  0.010478 at 160 panels; that design was not solved at 284.
- **P2.** No published shape. The episode reaches L/D 349.97 / 343.90 against the published XFOIL check of ≈ 327.
  The best finished search reaches 359.15 at 160 panels. One partial-run design reads 911 at 160 panels and 310.55 at
  284.
- **P3.** The best finished searches are within 0.5 % of Adler's Fig. 3 at Re 4e5–2e6, and 11–17 % below it at
  4e6–1e7. The LE-radius floor binds at high Re and the area floor at 4e5.

## 1. Solver of record (step 1)

`t2pub.py`, unchanged since step 1.

- XFOIL 6.99 (`dopt/bin/xfoil`), N-crit 9, free transition, ITER 100 (the CMPLXFOIL default).
- One call is one fresh XFOIL process. It runs every operating point of the problem in the listed order, each from
  the previous solution. If a point fails, the failed points run again in a new process from a fresh boundary layer
  (INIT). A point still unconverged makes the design invalid. CPU limit 60 s per process (the T2 family's limit).
- CD, CDf, CDp, CM and α are read from XFOIL's printed result line. XFOIL prints CD with five decimals, so the
  objective moves in steps of 1e-5 in CD: about 0.3 % of a P3 optimum (CD ≈ 0.0033) and about 0.3 % of P2's L/D.
  For P1 each printed CD carries a rounding error of up to 5e-6, about 0.05 % of P1's weighted mean. Section 6 shows what this does to a finite-difference finish.
- Shapes as the sources define them:
  - P1, P2: AeroSandbox Kulfan airfoil, N1 0.5, N2 1.0, 8 Bernstein weights per side, leading-edge modification;
    P2 adds the TE thickness. The NACA 0012 start is AeroSandbox's least-squares fit.
  - P3: pygeo DVGeometryCST, 4 weights per side, l0 = −u0, TE ±0.00126 (the NACA 0012 file's).
- Paneling: the search runs at 160 panels for P1 and P2 and 284 for P3 (each source's own XFOIL setting). Every
  design reported here is solved at both.
- Not on trace: the DAE-11 and CMPLXFOIL `naca0012.dat` coordinate files. P1's published shape is formed from the
  Kulfan weights printed in the AeroSandbox notebook; P3 is fitted to the analytic NACA 0012, whose TE matches the
  file's.

The three problems, exactly as published:

| | P1 Daedalus six-point | P2 ShapeBench single point | P3 Adler, Gray, Martins (CMPLXFOIL tutorial bounds) |
|---|---|---|---|
| Objective | min weighted mean CD over CL 0.8/1.0/1.2/1.4/1.5/1.6, weights 5–10 | max CL/CD at α 5° | min CD at CL 0.5 |
| Flow | Re = 5e5·(CL/1.25)^−0.5, M 0.03 | Re 1e7, M 0.2 | M 0.3 at Re 4e5, 8e5, 1e6, 2e6, 4e6, 8e6, 1e7; M 0.1 at Re 1e6 |
| Variables | 17: 8+8 Kulfan weights, LE weight | 18: P1's plus TE thickness | 7: u0..u3, l1..l3 |
| Constraints | CM ≥ −0.133 at each point; TE angle ≥ 6.03°; LE 180° (u0 > 0.05, l0 < −0.05); t(0.33) ≥ 0.128; t(0.90) ≥ 0.014; wiggliness ≤ 2× NACA 0012's | P1's set | area ≥ 0.85, LE radius ≥ 0.85, thickness ≥ 0.25 of NACA 0012's at 100 stations; α in [−10°, 10°] |
| Start | NACA 0012 | NACA 0012 | NACA 0012 |

## 2. Starts and published shapes (step 2)

Objective at 160 / 284 panels. Published XFOIL optima are given as the sources state them.

| Problem | NACA 0012 start | Published | On our XFOIL |
|---|---|---|---|
| P1 | invalid: converges only at CL 0.8 and 1.0; t(0.33) 0.119 < 0.128 | DAE-11, tutorial value 0.010571 | DAE-11 0.010577 / 0.010543. It breaks three published constraints: TE angle 4.6°, wiggliness 84× NACA 0012's, CM −0.1334 at CL 1.4 |
| P2 | L/D 94.3 / 93.7; fails t(0.33) | ShapeBench XFOIL check of its optimum ≈ 327; no shape printed | – |
| P3 4e5 | 0.01004 / 0.01006 | Fig. 3 ≈ 0.0063 | – |
| P3 8e5 | 0.00853 / 0.00854 | ≈ 0.0047 | – |
| P3 1e6 | 0.00806 / 0.00810 | ≈ 0.0043; Sec. 3.3: two optima 0.004766 and 0.004819 (284 panels) | – |
| P3 2e6 | 0.00695 / 0.00698 | ≈ 0.0035 | – |
| P3 4e6 | 0.00635 / 0.00638 | ≈ 0.00353 | – |
| P3 8e6 | 0.00602 / 0.00605 | ≈ 0.0033 | – |
| P3 1e7 | 0.00592 / 0.00597 | ≈ 0.0035 | – |
| P3 M0.1 1e6 | 0.00793 / 0.00795 | tutorial gives no value | – |

- P3's Fig. 3 values are read off the figure, so their last digit is uncertain. Adler et al. call the XFOIL optima
  above Re 1e7 impractically thick, with separation XFOIL likely does not capture, and state that every dip in
  their Sec. 3.3 landscape corresponds to transition moving across one panel.

## 3. Designer episodes from NACA 0012 (step 3)

Harness `ep.py`, logs `ep/<problem>.jsonl` (search paneling) and `ep/<problem>_<other>.jsonl` (the other paneling,
same designs, `eppan.py`).

- Claude was the designer. Each round is one file of eight reasoned moves (`moves/`), one solver call each, written
  after reading the previous round's results: per-point CD, CDf, CDp, CM, α, transition locations, and every
  constraint margin. A move changes camber or thickness at a Bernstein station, or sets, adds to or scales named
  variables, from the current best design or a named line. Designs are clipped to the published box, and the clip is
  logged.
- Order of work: first all constraints met, then the objective.
- Stop rule: three successive rounds that do not raise the best. The reading of record is "both": a design counts only
  if it is feasible at both panelings, and a round raises the best only if its design beats the old best at both. The
  160-only and 284-only readings are listed beside it. Every call is logged, including calls in rounds that ran after
  the stop round.

| Problem | First feasible (call) | End design: line, round | Objective at end, 160 / 284 panels | Stop round, 160 / 284 / both | Calls logged | Active published constraints at the end (margin < 2 %) |
|---|---|---|---|---|---|---|
| P1 | 5 | L162, r21 | 0.010699 / 0.010645 | none by r25 / none / 24 | 201 | t(0.33) 0.1281 (0.05 %); t(0.90) 0.0141 (0.4 %); CM at CL 0.8–1.5, −0.1306 to −0.1326 at 160; −0.1330 at CL 1.4 at 284 |
| P2 | 1 | L285, r36 | L/D 349.97 / 343.90 | none by r39 / 29 / 39 | 312 | wiggliness 1.998 W0 (0.1 %); t(0.33) 0.1287 (0.5 %); TE angle 6.106° (1.3 %); CM −0.1318 (0.9 %) |
| P3 4e5 | 2 | L96, r13 | 0.00652 / 0.00652 | 16 / 16 / 16 | 128 | area 0.858 A0 (1.0 %) |
| P3 8e5 | 3 | L112, r15 | 0.00500 / 0.00500 | 18 / 18 / 18 | 144 | none |
| P3 1e6 | 2 | L126, r16 | 0.00462 / 0.00463 | 19 / 20 / 19 | 160 | none |
| P3 2e6 | 2 | L243, r31 | 0.00374 / 0.00374 | none by r34 / 34 / 34 | 272 | none |
| P3 4e6 | 2 | L157, r20 | 0.00392 / 0.00397 | 23 / none by r25 / 23 | 200 | none |
| P3 8e6 | 2 | L69, r9 | 0.00530 / 0.00533 | 12 / 12 / 12 | 96 | area 0.8595 A0 (1.1 %) |
| P3 1e7 | 2 | L280, r36 | 0.00333 / 0.00336 | 39 / 39 / 39 | 312 | none |
| P3 M0.1 1e6 | 2 | L113, r15 | 0.00457 / 0.00458 | 18 / 19 / 18 | 160 | none |

How the episodes ended:
- **P1.** Weighted CD is 1.2 % (160) and 1.0 % (284) above DAE-11, and the end design meets every published
  constraint at both panelings. DAE-11 does not: TE angle 4.6°, wiggliness 84 W0, CM at CL 1.4. The end shape is
  close to DAE-11's: t_max 0.128 at x 0.35 (DAE-11 0.128 at 0.33), camber 7.0 % at 0.42 (6.6 % at 0.44), lower
  surface concave from 0.10 to the TE. Wiggliness is 0.67 W0, so the 4× reading changes nothing for P1.
- **P2.** L/D is 7 % (160) and 5 % (284) above ShapeBench's published XFOIL value. Under the 4× wiggliness reading
  (W ≤ 4 W0 instead of the code's 2 W0, `wig4.py`), 24 of the 312 lines have W between 2 and 4 W0 (largest 2.37 W0).
  None of them beats the 2× best at 160 panels or under the "both" reading. At 284 panels alone the 4× best is L284
  at 344.54 against 344.23 (0.09 %).
- **P3.** Seven of the eight ends have no published constraint active, and the objective itself stops them. Each end
  sits at a drag minimum at CL 0.5, at the edge of a laminar bucket. At 2e6, for example, CD is 0.00374 at CL 0.50
  and 0.00856 at 0.55. At 1e7 thickening beyond the area floor lowers drag: the end has area 1.44 A0 and t_max 0.166.
  At 8e6 the episode stopped in a family with upper transition at 11 % chord (CD 0.00533). The searches below find
  the aft-transition family there (0.00301).
- Against Adler's Fig. 3 the P3 episode ends are at +3.5 % (4e5), +6.4 % (8e5), +7.4 % (1e6; 3 % below the Sec. 3.3
  optimum 0.004766), +6.9 % (2e6), +11 % (4e6), +61 % (8e6) and −4.9 % (1e7).

## 4–6. Search, end designs, local finish

Closed under the ruling; see `T2_T1_PUBLISHED_STATUS_20261212.md`.
- **Scripts:**
  - `t2_search.py` (version 3, replay resume): DE and CMA-ES at library defaults, then the SLSQP + SLP finish.
  - `s5_eval.py`, `s5_table.py`: end-design readings.
  - `s6_finish.py`: finish analysis.
  - `t2_status.py`, `t2_cpu.py`: tally at close, from logs only.
- **Run records:** `srch/<problem>/<start>_<algo>_<idx>.{json,calls.jsonl,progress.json,finish_calls.jsonl}`.
- **Earlier cut runs:** `srch_cut0912/`.
- **End-design readings:** `s5/` (the 09:30 bests and the P2 partial run at index 7).

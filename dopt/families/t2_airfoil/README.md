# T2 — airfoil shaping (XFOIL 6.99)

**Solver of record:** XFOIL 6.99 (M. Drela, GPL), built from the MIT source tarball on trace (`/trace/home/wxu2/dopt/envs/bin/xfoil`; set `DOPT_XFOIL` to override). The settings:
- viscous run at the stated Re, Mach and α, free transition with Ncrit = 9;
- PANE with 160 panels and ITER 250;
- an α ramp in 1° steps from 0 to the target α (then 0.5° steps once if the target point does not converge);
- a fresh XFOIL process for every run (no warm start carried between calls), limited to 60 s of CPU time (RLIMIT_CPU, so the cut-off does not depend on node load) with a 600 s wall backstop. If the target point does not converge on a 1° alpha ramp, a second fresh process retries with a 0.5° ramp. A cut-off and a non-converged target point return the same failure text.

There is no surrogate anywhere.

**Shape:** Kulfan CST on each surface. The class function is √x(1−x), the Bernstein order is 5 (6 coefficients per side), and the trailing-edge thickness is fixed at 0.0025 c.

CST is linear, so camber and thickness split exactly: c_i = (A_u,i + A_l,i)/2 and t_i = (A_u,i − A_l,i)/2. The leading-edge radius is t_0²/2.

## Verbs

| verb | arguments | effect |
|---|---|---|
| `MOVE_CP(side, i, dy)` | upper/lower, i = 1..5, \|dy\| ≤ 0.03 c | Raises the surface by dy at control point i's station. The stations are x = 0.231, 0.385, 0.538, 0.692, 0.846 (the peaks of the Bernstein bumps), and the surface follows smoothly around each. |
| `SCALE_THICKNESS(scale)` | 0.5–2 | Multiplies the parent design's thickness distribution by scale about the camber line (exact). Relative: repeated scales compound; the LE radius scales by scale². |
| `SET_CAMBER(m, p)` | m 0–0.09, p 0.15–0.7 | Replaces the mean line with the NACA 4-digit mean line (least-squares in CST); the thickness is kept. |
| `SET_LE_RADIUS(r)` | 0.002–0.04 c | Sets the leading-edge radius; the camber is kept. |
| `BUNDLE[...]` | | Applied or refused as a whole. |

`apply()` refuses:
- out-of-range arguments;
- shapes whose surfaces cross;
- t/c > 0.35.

A no-op edit is not refused: the design and its key stay the parent's (the harness counts a revisit).

## Objective and constraints

- **Objective:** maximise L/D = CL/CD at the stated condition.
- **Constraints:**
  - `CL >= CL_min`;
  - `t_max >= t_min` (max t/c);
  - `CM >= CM_min` (quarter chord).
- **Invalid:** no converged viscous point at the target α. The call still counts, and the failure is reported.

## Printout

`render` shows:
- XFOIL's polar line at the condition (α, CL, CD, CDp, CM, Top_Xtr, Bot_Xtr) and L/D;
- the geometry (max thickness and camber with their x positions, LE radius, TE thickness);
- Cp on the upper and lower surfaces at 14 x stations, from XFOIL's CPWR;
- the constraint checks.

## Generator (`make_problem(index)`)

The conditions are AirfRANS-like:
- Re 2–6 × 10⁶, Mach 0.05–0.3, α 1–6°;
- the start is a NACA 4-digit section (m 0–6 %, p 0.2–0.6, t 8–18 %) fitted in CST.

Per spec §10, T2's problem volume comes from this NACA/CST generator. AirfRANS supplies only the condition ranges, RAE2822 supplies witnesses and a failure prior (it is one airfoil at one condition), and IDEALLab/airfoil_v0 is not used.

- **Start:** 50/50 between two kinds.
  - *repair*: CL_min sits 0.08–0.3 above the start's CL; the thickness requirement may also be missed.
  - *headroom*: the start is feasible.
- **Ordinary witness:** the best feasible NACA 4-digit section from a catalogue grid (m 0–6 %, p 0.3/0.4/0.5) at t = t_min + 0.005.
- **Better witness:** pattern search on the 12 CST coefficients from the ordinary witness (480 XFOIL calls), keeping feasible L/D gains only. A problem whose better witness is not strictly better than the ordinary one is redrawn.
- **Group:** `T2/naca4/<start section>` (e.g. `T2/naca4/NACA 2412`), about 385 groups.
- **Budget** B = 40.

## Measured solve time

See `dopt/families/REPORT.md`.

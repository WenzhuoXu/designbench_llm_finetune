# T4 — 2-D continuum thermal layout (scikit-fem)

## Solver

Steady 2-D heat conduction in a populated board, assembled with scikit-fem and solved with a scipy sparse direct solve:
- P1 triangles, h ≈ 1–1.3 mm, about 9–18 k nodes;
- quadrature order 3, with coefficients evaluated at the quadrature points.

The governing equation:

    -div(G grad T) + 2 h_air (T - T_air) + h_sink chi_pad (T - T_cool) = q

- G = k_board · t_board + k_sheet · t_sheet is the in-plane conductance per region.
- q = P_i / footprint_i on each component.
- The edges are adiabatic.
- Junction temperature: Tj_i = max board T under the footprint + θ_jb,i · P_i.

## Backend disjointness

EngiBench HeatConduction2D is withheld whole (split i). It runs dolfin-adjoint/FEniCS inside the Docker image `quay.io/dolfinadjoint/pyadjoint:master` (EngiBench `problems/heatconduction2d/v0.py` and `shared.py`). T4 uses neither FEniCS nor dolfin-adjoint, nor EngiBench's meshes, geometries or data.

The problem differs too. HeatConduction2D is a SIMP density field on a unit square with a sink on the boundary. T4 places discrete components and cold-plate pads, and adds sheets and copper fill per region.

The withheld Beams2D runs on numpy/scipy/cvxopt (the 88-line SIMP code). T4 shares only scipy's generic sparse solver with it.

## Verbs (lengths in mm)

| verb | arguments | effect |
|---|---|---|
| `PLACE(component, x, y)` | a movable component, centre in mm | Moves its footprint. |
| `ROTATE(component)` | | Turns the footprint 90°. |
| `MOVE_SINK(sink, x, y)` | S1.., pad centre | Moves a cold-plate pad. The whole pad must stay inside the cold-plate zone, and pads must not overlap. |
| `ADD_SPREADER(region, material, t)` | grid cell `B3` (several cells take a BUNDLE); Cu 0.035–2, Al 0.1–3, PGS 0.017–0.1 mm | Bonds a sheet over the cell, replacing any sheet already there. |
| `REMOVE_SPREADER(region)` | | Removes the sheet. |
| `SET_REGION_K(region, k)` | k_board .. k_board + 0.5 (390 − k_board) W/mK | Raises the board's in-plane k by copper fill. |
| `BUNDLE[...]` | | Applied or refused as a whole. |

`apply()` refuses:
- footprints closer than 1 mm to the board edge or to each other;
- footprints on a keep-out, or on the cold-plate rail (the clamp zone, where no component may sit);
- moving a fixed component;
- pads outside the zone or overlapping;
- out-of-range sheet thickness or k.

A no-op edit is not refused: the design and its key stay the parent's (the harness counts a revisit).

## Objective and constraints

The resolution says T4 is judged on cost past feasibility.

- **Objective:** minimise the added thermal-management cost in USD, from the brief's price table:

  | item | price |
  |---|---|
  | Cu sheet | 0.05 $/cm² + 0.10 $/(cm²·mm) |
  | Al sheet | 0.04 $/cm² + 0.03 $/(cm²·mm) |
  | PGS (graphite) | 0.45 $/cm² + 2.5 $/(cm²·mm) |
  | copper fill | 0.25 $/cm² × fill fraction |

  Per unit of conductance, the materials trade off cost (thick Al is cheapest), mass (graphite is lightest) and thickness limits.
- **Constraints:**
  - `Tj_<U> <= limit` for every component;
  - `T_board_max <= 130 C`;
  - `added_mass <= budget` (g). This counts the sheets plus the copper fill above the laminate: fill fraction × (ρ_Cu − ρ_laminate) × t_board × area. The budget is 1.3–2.5 × the lightest uniform sheet that meets the thermal limits on the start layout.

## Printout

`render` shows:
- mesh size;
- the energy balance (heat in, per-pad heat to the cold plate, heat to air);
- per component: board T mean and max under the footprint, and Tj against its limit;
- the maximum temperature of each A1..E4 region as a grid;
- the board's max and min temperature and the location of the max;
- the added mass (sheets and fill);
- the checks.

## Generator (`make_problem(index)`)

The parametric board:
- 80–160 × 60–120 mm, k_board 8–30 W/mK, h_air 5–15 W/m²K;
- 4–7 components (CPU, FPGA, PMIC, DRAM, LDO, PA, MOSFET), each with θ_jb and its own Tj limit; sometimes one is fixed;
- 0–2 keep-outs;
- a cold-plate zone along one edge (20–35 % of the board deep) holding 1–2 pads;
- coolant at 25–40 °C, h_sink 1.5–5 kW/m²K.

**Power calibration.** Temperatures are affine in the power scale. The scale is set so that two things hold:
- the board *after a layout search with no hardware* still misses its worst limit by 8–30 K;
- the start layout with a full 2 mm copper sheet is feasible.

Placement alone therefore cannot reach zero cost. The layout search evaluates, for every part, all 84 grid points (7 × 6, both rotations) and the rail-flush positions (footprint against the cold-plate rail, both rotations, at the pad centres and 7 stations along the rail). A problem is redrawn when:
- a full 2 mm Cu sheet cannot meet the limits at the calibrated power;
- the same layout search at the final powers, with no hardware, meets the limits;
- the better witness is not strictly cheaper than the ordinary one.

- **Start:** even indices are *repair*, odd indices *headroom*.
  - *repair*: a random legal layout with no hardware (infeasible).
  - *headroom*: a uniform sheet of any material at 1.1–2× its least feasible thickness, within the mass budget and dearer than the ordinary witness. If no such sheet exists, the problem falls back to a repair start.
- **Ordinary witness:** the start layout under one uniform sheet: the cheapest of Cu, Al and PGS at its least thickness that meets the thermal limits (bisection), within the mass budget.
- **Better witness:**
  1. pattern search over pad and part positions on the worst thermal margin (the layout search above, 6 passes);
  2. re-sizing to the cheapest uniform sheet;
  3. region by region, removing, thinning, or swapping material (Al ×2 thickness, Cu, PGS 0.05 mm) while the board stays feasible and gets cheaper.
- **Budget** B = 40.

## Measured solve time

See `dopt/families/REPORT.md`.

# T3 — 3-D truss frames (frame3d2, heavy coupled class)

**Solver:** the existing frame3d2 linear direct-stiffness analysis of a pin-jointed space truss. The physics, ground structures, loads and start designs come unchanged from frame3d2. `legacy/` is a byte-for-byte copy of `dataxp/{domain,potential}.py` and `dataxp/domains/frame3d{,2}.py` from branch `datav4-corpus`; frame3d2 last changed in 3dfec08.

**Class:** only the heavy load class (`frame3d2.py` lines 91–135). The load is scaled until aluminium sized by FSD without the tube-size cap would need 1.03–1.25× the largest tube made (r = 0.12 m). The most loaded members therefore cannot be repaired by radius alone; the extra capacity has to come from material, bracing or geometry. The generator draws frame3d2 problems with a seeded rng and redraws until a heavy one comes out.

## Verbs

These are the owner's frame3d2 verb surface of 2026-10-23.

| verb | arguments | effect |
|---|---|---|
| `SET_RADIUS(member, radius)` | member number (`5` for m5), r in 0.004–0.12 m | Sets the tube radius (wall = 0.2 r). |
| `SET_MATERIAL(member, material)` | `Al6061T6` \| `S355` \| `Ti6Al4V` (aliases Al/St/Ti) | Changes the material; the radius is kept. |
| `INSTALL_MEMBER(member)` | an optional or removed member | Installs it with its listed radius and material. |
| `REMOVE_MEMBER(member)` | an installed member | Removes it: no stiffness and no mass. |
| `MOVE_JOINT(joint, axis, offset)` | joint number (`44` for J44), x/y/z, offset within ±0.25 × bay | Sets the new total offset from the initial position. A loaded joint's axial coordinate is locked. |
| `BUNDLE[...]` | several of the above | Applied or refused as a whole; each element's state is reported. |

Ids are the bare numbers the printouts write after m and J (the owner's verb surface). `apply()` writes the values exactly as given. It refuses:
- out-of-range values or unknown ids (the parser refuses these first);
- moves along a locked axis;
- a bundle that leaves no member installed.

Installing an installed member, removing a removed one, or writing the current value is a no-op: the design and its key stay the same, and the harness treats it as a revisit.

A mechanism is not refused; the solver reports it.

## Objective and constraints

- **Objective:** minimise total mass of the installed members (kg).
- **Constraints:**
  - `FOS_buckling_min >= 1.5`: pin-ended Euler buckling, compression members only.
  - `FOS_yielding_min >= 1.5`.
  - `max_deflection <= limit` (mm). The limit is 0.70–1.0 × the deflection of the sound start design.
- **Invalid:** a mechanism (singular stiffness) or a deflection above 0.1 × span.

## Printout

`render` prints frame3d2's native analysis results:
- per installed member: nodes, kind, place, material, r, L, N, stress, FOS_yield and FOS_buckling;
- per free node: displacements;
- mass, the largest deflection, and the constraint checks.

None of the legacy observation's what-if hints is printed: no redundancy, deflection share, removal outcome, needed radius, or joint sensitivity.

## Generator (`make_problem(index)`)

- **index → frame3d2 index:** the family is index % 3 (tower, cantilever, bridge) and the bay count comes from the ladder.
- **Start:** 50/50 between two kinds.
  - *repair*: frame3d2's damaged, infeasible start.
  - *headroom*: that start field-repaired by a crude rule (failing members ×1.1 or a stronger material), then every tube ×1.1. The result is feasible and over-built.
- **Ordinary witness:** frame3d2's own reference construction. It takes the lighter feasible of aluminium FSD and material-selected FSD on the base topology, uniformly scaled to the deflection limit. If neither is feasible it is repaired by the rule above.
- **Better witness:** the ordinary witness improved while it stays feasible and gets lighter:
  - for each member, the minimum feasible radius for each material (bisection);
  - member removals;
  - joint steps.

  This repeats until there is no gain.
- `prior_evals` is empty; the ingest workstream fills it.
- **Budget** B = 40.

## Measured solve time

See `dopt/families/REPORT.md`.

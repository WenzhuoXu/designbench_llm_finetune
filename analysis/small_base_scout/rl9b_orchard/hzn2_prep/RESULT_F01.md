# Readout F, parts F0 + F1 (coordinator 12-08 19:50): move classes and the move-class profile

Stored episodes only, CPU, seed 0, B = 40.
- **Train:** the 200 v4 train problems, Flash teacher (`hzn2/teacher_v4`) and cs3 (`pool_v1_9b/episodes`).
- **Held-out:** the 40 held-out problems, cs3, run2 g40, run2k g32 and 27B g24 (readout D's files).
- **Size:** 23,221 decisions in 560 episodes. One teacher episode and one 27B episode used fewer than 40 charged calls.
- **Code:** `readout_f.py` builds the per-decision table (`f_table.jsonl` on Orchard, `hzn_split/out_f`); `f1_pooled.py` pools it.
- **Tables:**
  - `out/f/f_f1.md`: per family × policy × call band × phase, with the per-class breakdown;
  - `out/f/f_f1_pooled.md`: pooled over bands, with hit rate by band;
  - `out/f/f_f0.json`: verb counts and MULTI mixes;
  - `out/f/f_verbs.out`: verb inventory with argument patterns over every stored set, hzn1 included.

## F0: verbs → classes (for review)

| family | verb (arguments) | class | note |
|---|---|---|---|
| T1 | SET_W, SET_L (device group, value); SET_BIAS (source, value); SET_CC (capacitor, value); SET_RZ (resistor, value) | SIZING | |
| T1 | SET_M (device group, integer) | SIZING | discrete multiplier |
| T1 | MATCH (devA, devB) | MULTI | in the T1 grammar (harness families/t1_analog/env.py:232: copies one device's W, L, m to another); 0 uses in any stored episode |
| T2 | MOVE_CP (upper\|lower, index, value) | SIZING | one CST coefficient |
| T2 | SET_LE_RADIUS (value) | SIZING | |
| T2 | SCALE_THICKNESS (factor) | SIZING | global: one scalar on every thickness coefficient |
| T2 | SET_CAMBER (max camber, position) | SIZING | global: rewrites every camber coefficient |
| T3 | SET_RADIUS (member, value) | SIZING | |
| T3 | SET_MATERIAL (member, material) | SELECTION | |
| T3 | INSTALL_MEMBER (member), REMOVE_MEMBER (member) | STRUCTURE | |
| T3 | MOVE_JOINT (joint, axis, value) | PLACEMENT | |
| T4 | PLACE (component, x, y), MOVE_SINK (sink, x, y) | PLACEMENT | |
| T4 | ROTATE (component) | PLACEMENT | discrete, 90° |
| T4 | REMOVE_SPREADER (cell) | STRUCTURE | |
| T4 | SET_REGION_K (cell, k) | SIZING | continuous conductivity |
| T4 | ADD_SPREADER (cell, material, thickness) | by the parent design | empty cell → STRUCTURE; same material → SIZING (thickness); other material → SELECTION |

**Does not fit one class:**
- Bundles. A decision's class is the one class its sub-actions share; MULTI means the sub-actions are mixed. Bundles are the common case in T3. The 1-action share of T3 decisions with an action:

  | teacher | cs3 train | cs3 held-out | g32 | g40 | 27B |
  |---|---|---|---|---|---|
  | .09 | .13 | .12 | .09 | .22 | .27 |
- Mixed bundles, charged calls, all sets:
  - T3: SELECTION+SIZING 363, PLACEMENT+SIZING 71, SIZING+STRUCTURE 55.
  - T4: PLACEMENT+SIZING 489, PLACEMENT+STRUCTURE 196, SIZING+STRUCTURE 146.
- T2's two global verbs.
- T4 ADD_SPREADER, whose class depends on the parent design.
- T1 and T2 have only SIZING verbs, so their class profile is all SIZING (≥ .97 for every policy). Within those families the stored per-decision table carries `verbs`, `global` (T2), `n_sub`, `elements` and `step` for any finer split.

## F1: what the profile shows (pooled over bands; per-band cells in `f_f1.md`)

**Definitions**
- Phase = the incumbent before the call: infeasible / f < 1 / f ≥ 1, with f the train-style witness fraction.
- Hit = the call beats the incumbent:
  - feasible phases: a feasible design better than the incumbent;
  - infeasible phase: the held state improves (feasible, or lower total violation).
- df = f gain per hit, feasible phases. The witness is the record one on held-out and the train-style (file) one on train.
- Cells under 30 decisions are marked * in the tables.

**Hit rate, all calls (train: teacher / cs3).** T1 .29 / .28, T2 .53 / .46, T3 .37 / .33, T4 .46 / .37.

**T4 repair: placement.**
- Infeasible-phase calls are mostly PLACEMENT: teacher .45, cs3 .58 (train) and .63 (held-out).
- Their hit rate:

  | | teacher train | cs3 train | cs3 held-out | g40 | g32 | 27B |
  |---|---|---|---|---|---|---|
  | n | 34 | 145 | 47 | 10* | 8* | 6* |
  | hit | .71 | .23 | .11 | .40 | .50 | .83 |

- Refused share of T4 infeasible-phase calls:

  | | teacher | cs3 train | cs3 held-out | g40 | g32 | 27B |
  |---|---|---|---|---|---|---|
  | refused | .15 | .52 | .49 | .21 | .54 | .13 |

- T4 infeasible-phase hit rate:

  | | teacher | cs3 train | cs3 held-out | g40 | g32 | 27B |
  |---|---|---|---|---|---|---|
  | hit | .83 | .36 | .16 | .54* | .29 | .73* |

**T4 and T3 feasible phases: placement almost never gains.**
- T4 PLACEMENT hit rate at f ≥ 1: teacher .01 (286 calls), cs3 .02 (188), held-out .00–.03 for every arm. At f < 1: teacher .00 (36), cs3 .02–.10.
- T3 MOVE_JOINT: hit .00–.03 in both feasible phases for teacher (58 + 202 calls) and cs3 (64 + 102). It is 9–14% of their T3 feasible-phase calls.
- T4 PLACEMENT share in feasible phases: teacher .14–.17, cs3 .15–.24.

**Where feasible-phase gains come from**
- **T4 SIZING** (region k, same-material spreader thickness): hit .41–.68 for every policy.
- **T4 STRUCTURE**, spreader add/remove:
  - teacher f ≥ 1: hit .70 (70 calls), df/hit +.346;
  - cs3 train: .40 (78), +.256.
- **T3 SIZING** (radius):

  | | teacher train | cs3 train | cs3 held-out | g40 | 27B |
  |---|---|---|---|---|---|
  | hit at f < 1 | .40 | .36 | .35 | .55 | .38 |
  | hit at f ≥ 1 | .43 | .34 | .38 | .53 | .43 |

**run2 g40 vs cs3 on held-out**
- T3 STRUCTURE share at f < 1 rose from .02 to .16, with hit .42 (26* calls); at f ≥ 1 from .03 to .10. T3 hit rate overall .46 vs .34, but df/hit .038 vs .058.
- T4: the refused share in the infeasible phase fell .49 → .21 and the infeasible-phase share of calls fell .19 → .07.
- T1 and T2 move very little.

**Infeasible designs while the incumbent was feasible**

| family | teacher | cs3 train | held-out arms |
|---|---|---|---|
| T1 | .48 | .43 | .45–.57 |
| T2 | .25 | .28 | .22–.33 |
| T3 | .58 | .58 | .47–.62 |
| T4 | .39 | .36 | .37–.44 |

**Refused / malformed outside T4**
- Under .03 for every policy, with two exceptions:
  - cs3 T3 infeasible phase: refused .05, malformed .10;
  - 27B T3: malformed .09 over all calls (.30 in the infeasible phase, 23*).

## What the stored files cannot give for F0/F1

- No class split inside T1 and T2 beyond SIZING. Their grammars hold no other verb class (MATCH is never used).
- The held-out cells per family × band × phase are small: 10 problems; most band cells are under 30 and are marked.

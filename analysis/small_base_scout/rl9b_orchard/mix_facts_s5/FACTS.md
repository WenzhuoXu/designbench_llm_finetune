# Step-5 row-mix facts (coordinator 12-13), read from files only

## 1. rows_r3 (drc /home/wxu/dopt_9b/rows_r3/rows_r3.jsonl, sha1 5d176e3ce9b1)

All 13,578 rows are teacher rows: deepseek-v4.1-flash, episodes `*__teacher_dsv41f__s*`.

| family | repair (phase repair) | improve after a repair start (feasibility reached in the episode) | improve from a headroom start | total |
|---|---|---|---|---|
| T1 | 974 | 864 | 1,124 | 2,962 |
| T2 | 330 | 2,012 | 1,541 | 3,883 |
| T3 | 346 | 1,552 | 1,254 | 3,152 |
| T4 | 255 | 1,908 | 1,418 | 3,581 |

kept_by: episode, except T1 progress 66.

## 2. What in a T4 row is solver output

The examples read:
- teacher row T4_board_0000 s1 j4;
- the same board 0018 s0 first prompt under the old solver (meas_r3) and under rev2 (t4r2/meas_cs3), diffed line by line.

| part | content | on rev2 |
|---|---|---|
| system | brief, components, rules, prices, OBJECTIVE / CONSTRAINTS, verbs, budget, reply format | identical (0 diff lines; brief_text, design0, constraints, objective equal in v4 vs v4.2 records) |
| user: DESIGN blocks, "CALL k: design #k = ACTION on #p", refusal messages, BUDGET | design state and rule checks (geometric) | identical |
| user: the reading (heat in / to cold plate / to air, component table board T mean/max and Tj, region maximum table, board max/min, constraint values with VIOLATED/ok and margins, FEASIBLE) and the one-line summaries of older calls (feasible, Tj..., T_board_max, worst margin) | solver output | changes (every temperature, heat flow, Tj, margin; FEASIBLE where a design sits near a limit) |
| user: added cost / added mass lines | set by the design (prices, densities) | identical |
| user: INCUMBENT line | which design is best feasible: depends on FEASIBLE | changes where feasibility changes |
| assistant (the supervised reply) | rationale + ACTION + PARENT; rationales quote readings ("board max 72 vs 130") | the text is fixed; its numbers are old-solver numbers |

lab27 screened rows have the same structure: the state's prompt from build_messages and the 27B reply as the
completion.

## 3. lab27 rounds 1-4 (Orchard lab27/run, run2, run3, run4; states_lab27{,_r2,_r3,_r4}.jsonl)

The C/<unit>.jsonl logs (header, supplied, decisions) hold for every decision:
- parsed action_text, parent and rationale;
- reply, outcome, incumbent and context (messages, hash).

The prefix decisions are included. Designs are rebuilt from design0 by the logged actions (dopt replay), so
Episode.from_log(resolve=True) on a rev2-loadable record re-solves every call, and build_messages rebuilds the prompt (as
t1pub_cs3/code/prompt_diff.py does).

Problem records:
- Rev2 needs a v4.2 record: ThermalEnvR2 refuses v4 records.
- 49 of the 50 v4 train boards have one, lab27/r5/data/T4_v42_train_prelim.jsonl. Only set, reading0, solver, relabel,
  solve_seconds and witnesses differ from v4.
- T4_board_0008 has none, and it holds 31 of the 1,540 states.

| round | T4 states | 27B continuation logs | 9B sibling logs | solves in those logs (27B / 9B) |
|---|---|---|---|---|
| r1 | 400 | 612 | 1,164 | 12,805 / 23,682 |
| r2 | 400 | 762 | 1,200 | 15,821 / 24,400 |
| r3 | 370 | 508 | 1,110 | 10,726 / 22,920 |
| r4 | 370 | 740 | 1,110 | 16,055 / 24,061 |
| all | 1,540 | 2,622 | 4,584 | 55,407 / 95,063 = 150,470 |

CPU estimate:
- A rev2 T4 solve takes 0.095 s on Orchard (harness_r5 solver check). drc's verify ran 1,255 rev2 calls in 10.7 s on 12
  workers.
- 150,470 solves come to about 4 CPU-hours of solving, plus replay and prompt building: roughly 5-10 CPU-hours, if
  trace's cores are of the same class.

## 4. T4 teacher rows in rows_r3

- 3,581 rows from 220 teacher episodes on the 50 v4 train boards.
- All 220 logs exist on drc: 183 in rows_r3/src/teacher_dsv41f/ and the 37 seed-0 ones in rowcheck/teacher/teacher_T4/teacher_dsv41f/.
- Each log has a header with the full problem record and every decision's action and parent, so it is replayable the same way.
- 4,680 solves, about 0.15 CPU-hours.
- The rows were built from the logs by rows_r3/code/build_rows_r3.sh, so the rebuild is that builder on the re-solved logs.
- T4_board_0008 (no v4.2 record) carries 21 of the rows.

## 5. Old T1 / T2 rows against T1pub / T2pub

T1 against T1pub:
- Same verbs and argument forms: SET_W(device, w), SET_L(device, l), SET_M(device, m), SET_BIAS(source, value),
  SET_CC(cap, value), MATCH(devA, devB), BUNDLE[...].
- Differences:
  - T1 devices are matched groups with instance multipliers (gm1_P, BIASCM_P, ...). T1pub has single devices (gm1_PMOS, BIASCM_NMOS, ...).
  - Ranges: T1 W 0.42-100, L 0.15-20, m 1-2000, I 0.05-500 uA, C 0.01-100 pF. T1pub W 0.42-10, L 0.15-1, m 1-100,
    I 1-40 uA, C 1-100 pF (R 0.1-1000 kohm listed).
  - T1 SET_BIAS covers bias currents or voltages; T1pub covers currents.
  - Objective and limits: T1 minimises power with 3 limits (gain, UGF, PM). T1pub maximises FOML+FOMS with 11 limits.
- Both prompts state the objective and the limits explicitly (OBJECTIVE / CONSTRAINTS lines and the brief).

T2 against T2pub:
- Shared verbs: MOVE_CP(side, i, dy), SCALE_THICKNESS(scale), SET_CAMBER(m, p), SET_LE_RADIUS(r), BUNDLE.
- T2pub adds SET_WEIGHT(side, i, value).
- Different forms:
  - MOVE_CP: i 1-3 at x 0.333/0.556/0.778 and dy ±0.3, against i 1-5 at 0.231-0.846 and dy ±0.03.
  - SCALE_THICKNESS: 0.1-5 on thickness weights, against 0.5-2 on the thickness distribution.
  - SET_LE_RADIUS: 0.0005-0.125 analytic u0²/2, against 0.002-0.04.
  - CST order: 3 (4 weights per surface) against 5.
- Objective and limits: T2 maximises L/D at a fixed angle of attack with CL, t/c and CM limits. T2pub minimises CD at
  CL 0.5 with limits on thickness ratio, area ratio, LE radius ratio and alpha bounds.
- Both state the objective and limits explicitly.

Sources: rows_r3 row messages[0] of T1_Ramos_PFC_Pin_3_0106 and T2_naca_0069; T1pub_Fan_SMC s0 and T2pub_03 s0 first
prompts (drc t1pub/t2pub meas_cs3).

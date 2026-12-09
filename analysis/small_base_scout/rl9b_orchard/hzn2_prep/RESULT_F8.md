# Readout F8: T4 start designs, estimator c's clip, placement and class change, T1/T2 element split (coordinator 12-08, after F0+F1 and after F2–F7)

Stored files only, CPU, no new runs.

Sources:
- `f8/f_t4start.out`: T4 problem files, from `f8/f_t4start.py`.
- `f8/cap1_u1.md` and `f8/run2_u41.md`: the stored rows of the update, from `f8/clip_share.py` and `f8/recon_S.py`.
- `f8/f_f8.md`: the per-decision table `out_f/f_table.jsonl`, from `f8/f8.py`.

## 1. T4 start designs, train vs held-out (problem files)

The start builder is the same in both sets:
- a **repair** start has **0 sheets**;
- a **headroom** (improve) start has **20 sheets**, covering every spreader cell;
- **no start has a filled region**, in either set.

The train and held-out sets differ only in their mix of the two start types. The mix comes from the v4 split rule (`v4/T4/READY`): train repair : headroom = 3 : 1, held-out 5 + 5.

| set | problems | repair starts (0 sheets) | headroom starts (20 sheets) | sheets, median [range] | filled regions |
|---|---|---|---|---|---|
| train (the T4 50 of the 200) | 50 | 38 | 12 | 0 [0–20] | 0 in all |
| held-out (heldout_rev2) | 10 | 5 | 5 | 10 [0–20] | 0 in all |

F5's T4 line ("train start has no sheets; held-out 10–20") reported medians over the episodes with a feasible end. At the source, each start type has the same sheet count in both sets.

**How the held-out T4 starts were built**
- Generator and pool: the same generator as train (`t4_thermal.make_problem` v1, commit dedf70c), drawn from the same 116-problem pool (`T4_snapshot_116`). For all 10 held-out and all 50 train problems, design0 is identical to the pool record.
- Groups: the held-out groups (zone0/n5, zone0/n7, zone1/n7, zone3/n7) appear neither in train nor among the pilot1 groups.
- v4.1 changed only the witnesses: a new record search, seeded from the best known designs.
- rev2 changed only `objective.q_scale` to log.
- design0 is identical in v4, v4.1 and rev2, and in all 10 cs3 held-out episode headers.

**Witness designs**

| set | witness | sheets, median [range] | filled regions, median [range] | sheet materials (all sheets) |
|---|---|---|---|---|
| train | better | 6.5 [1–17] | 0 | Al 302, PGS 51 |
| train | ordinary | 20 [20] | 0 | Al 600, PGS 400 |
| held-out | v4 better | 9.5 [1–20] | 0 | Al 88, PGS 12 |
| held-out | record (v4.1 better; the held-out score uses it) | **0** [0] | **2 [1–3]** | none |

Only the held-out record witness uses filled regions and no sheets. No train witness has a filled region.

## 2. Estimator c's clip

**Logging.** The clip count was never logged: no clip metric exists in run2's or cap1's log.

**Stored rows.** The rows the estimator saw are stored for two updates only:
- run2 update 41: the rollout cache keeps one update at a time;
- cap1 update 1.

**Method.** I recomputed both with the trainer's own `dopt_b1c_advantages`, on the rows rebuilt as `trainer._row_table` builds them.
- S for each update: for cap1, the eight-cell seed. For run2 update 41, S was rebuilt from the seed and the 40 logged range updates. Folding in update 41's logged range gives run2's final `adv_scale.json` exactly (difference 0.0).
- Check: the recomputed `adv_range` and `adv_share` equal the logged values for both updates.

| cell | run2 u41: clipped / contrast rows | cap1 u1: clipped / contrast rows |
|---|---|---|
| T1\|improve | 0 / 106 | (no rows) |
| T1\|repair | 0 / 86 | 1 / 165 |
| T2\|improve | 0 / 184 | (no rows) |
| T2\|repair | 0 / 53 | 0 / 57 |
| T3\|improve | 0 / 179 | (no rows) |
| T3\|repair | 0 / 29 | 2 / 136 |
| T4\|improve | 0 / 113 | 3 / 301 (abs advantage kept .939) |
| T4\|repair | 1 / 99 | 3 / 125 (kept .972) |
| all | **1 / 849 (0.1%)** | **9 / 784 (1.1%)** |

- **S_ref** (the clip level): run2 u41 .460, cap1 u1 .518. The improve cells' ranges (.07–.22) sit far below it, with divisor 1.
- **Run2 updates 1–40: not measured.** The episodes are stored, but the per-row r and u the estimator used are not. The mean and range over run2's 41 updates cannot be given.
- **Step of clipped improve rows:** there are 3 such rows, all from cap1 T4|improve, which is too few for a median.

## 3. Feasible-phase PLACEMENT and T3 class change after a miss (f_table)

Definitions:
- Feasible phase: the incumbent is feasible (f < 1 or f ≥ 1).
- PLACEMENT: T3 MOVE_JOINT; T4 PLACE / MOVE_SINK / ROTATE.
- any-PLA: bundles containing a placement sub-action.

**Held-out: g40 vs cs3**

| fam | policy | PLACEMENT share | any-PLA share | PLACEMENT hit | PLACEMENT calls / episode |
|---|---|---|---|---|---|
| T3 | cs3 | .053 | .064 | .000 | 2.0 |
| T3 | g40 | .085 | .090 | .094 | 3.2 |
| T4 | cs3 | .203 | .314 | .061 | 6.6 |
| T4 | g40 | .215 | .312 | .037 | 8.0 |

**Run2 did not reduce placement** in the feasible phase. g40 makes slightly more placement calls than cs3 in both families.

**T3, class change after a miss**

The next charged call's class differs from the missed call's class.

| set | policy | change share | hit after a class change | hit after the same class | changes / episode |
|---|---|---|---|---|---|
| held-out | cs3 | .261 | .179 | .447 | 6.7 |
| held-out | g40 | **.459** | **.417** | .584 | 9.6 |
| train | teacher | .321 | .235 | .451 | 7.9 |
| train | cs3 | .343 | .241 | .401 | 9.0 |

- **g40 changes class after a miss more often than cs3**, and its class changes hit .42 against cs3's .18.
- Almost all misses fall in the feasible phase.

**Charged calls per episode these take, cs3** (each episode = 40 charged calls)

| set | fam | feasible-phase calls | PLACEMENT (feasible) | any-PLA (feasible) | T3 class changes after a miss |
|---|---|---|---|---|---|
| train | T3 | 35.5 | 3.3 | 3.8 | 9.0 |
| train | T4 | 35.0 | 5.7 | 9.2 | – |
| held-out | T3 | 37.5 | 2.0 | 2.4 | 6.7 |
| held-out | T4 | 32.5 | 6.6 | 10.2 | – |

T1 and T2 have no placement verbs.

## 4. T1 / T2 split (follow-up to the F0+F1 reply)

Ranges below are over the six policy sets: teacher and cs3 on train; cs3, g40, g32 and 27B on held-out. Per-set rows are in `f8/f_f8.md`, section A.

### T1, improve phase: which parameter

| verb | share of calls | hit rate | median step | df/hit (train) |
|---|---|---|---|---|
| SET_CC | .10–.27 | .14–.24 | .13–.19 | |
| SET_BIAS | .12–.23 | **.50–.64** (highest) | **.01–.17** (smallest) | **1.08–1.64** (largest) |
| SET_W | .16–.25 | **.18–.36** (lowest) | | |
| SET_BIAS+SET_CC | .05–.19 | .06–.44 | | |
| SET_M | .045–.09 | .27–.73 | .54–.71 | |

Repair-phase calls are spread over CC, W, L, BIAS and M, with steps of .4–1.4. Repair SET_RZ hits .00–.20.

### T2, improve phase: which coefficient

| call kind | share of improve calls | hit rate |
|---|---|---|
| MOVE_CP, upper surface | .33–.43 (largest in every set) | .40–.65 |
| SCALE_THICKNESS | .07–.15 | .50–.77 |
| SET_CAMBER | .06–.25 | |
| SET_LE_RADIUS | .05–.12 | .00–.37 |
| MOVE_CP, lower surface | .01–.15 | .20–.56 |

MOVE_CP by coefficient-index third:
- The trailing-edge third takes .22–.53 of MOVE_CP calls.
- The leading-edge third takes .08–.15. It has the lowest hit rate (.22–.34) in every set except 27B (.55).

### T2: global vs single-coefficient calls

Global = the call contains SCALE_THICKNESS or SET_CAMBER. SET_LE_RADIUS is counted as single.

| phase | global share | global hit | single hit | df/hit, global | df/hit, single |
|---|---|---|---|---|---|
| improve | .20–.36 | .45–.57 | .33–.54 | .055–.086 | .059–.136 |
| repair | .81–1.0 (mostly SET_CAMBER) | | | | |

### T1 / T2: what follows a hit or a miss

| fam | after | continued (same element, same direction) | reversed | switched element |
|---|---|---|---|---|
| T1 | hit | .37–.53, hit .50–.70 | | .41–.59, hit .23–.42 |
| T1 | miss | .21–.34, hit .25–.41 | .12–.18, hit .19–.42 | .53–.63, hit .18–.26 |
| T2 | hit | .44–.59, hit .53–.74 | | |
| T2 | miss | .19–.26, hit .36–.58 | .30–.50, hit .35–.49 | .31–.47, hit .23–.53 |

### f ≥ 1 rows kept apart (train; df_tr)

**T3**

| policy | row | share of calls | hit | df share |
|---|---|---|---|---|
| teacher | SIZING | .78 | .43 | .977 |
| teacher | STRUCTURE | .013 | .22 | .004 |
| teacher | PLACEMENT | .145 | .010 | .002 |
| teacher | SELECTION+SIZING | .039 | .074 | .006 |
| teacher | SIZING+STRUCTURE | .015 | .048 | .002 |
| cs3 | SIZING | .78 | .34 | .977 |
| cs3 | STRUCTURE | .028 | .23 | .016 |
| cs3 | PLACEMENT | .093 | .000 | .000 |
| cs3 | SELECTION+SIZING | .054 | .12 | .003 |
| cs3 | PLACEMENT+SIZING | .016 | .000 | .000 |

**T4**

| policy | row | share of calls | hit | df/hit | df share |
|---|---|---|---|---|---|
| teacher | SIZING | .61 | .56 | .103 | .634 |
| teacher | STRUCTURE | .042 | **.70** | **.346** | .187 |
| teacher | PLACEMENT | .173 | .014 | | .003 |
| teacher | PLACEMENT+SIZING | .142 | .27 | .046 | .032 |
| teacher | SIZING+STRUCTURE | .022 | **.76** | **.341** | .105 |
| cs3 | SIZING | .645 | .49 | .110 | .763 |
| cs3 | STRUCTURE | .062 | .40 | .256 | .140 |
| cs3 | PLACEMENT | .149 | .016 | 1.35 (3 hits) | .071 |
| cs3 | PLACEMENT+SIZING | .078 | .24 | −.046 | −.018 |
| cs3 | SIZING+STRUCTURE | .025 | .36 | .196 | .038 |

- The negative df/hit of cs3's PLACEMENT+SIZING is as computed and has not been traced. hit and df_tr come from different incumbent series in the table builder.
- Held-out rows are in `f8/f_f8.md`, section C.
- F7 is not split by bundle: the 400 first actions contain 31 MULTI in total, and every cell already has 10 qualifying groups or fewer.

### Feasible-phase PLACEMENT per episode and its S_B worth (train)

- g = the mean per-call df_tr of the family's other classes (hits and misses) in the same phase and policy.
- S_B worth = Σ over the episode's PLACEMENT calls at f < 1 of 0.5 · min(g, 1 − f_before) · (0.7 (B − c + 1)/B + 0.3), with B = 40. This follows from S_B = 0.7 mean q + 0.3 q_B, with q = 0.5 + 0.5 clip(f).
- At f ≥ 1, q is saturated, so S_B worth is 0 there; the f units are given instead.

| fam | policy | PLACEMENT calls / episode, f < 1 | PLACEMENT calls / episode, f ≥ 1 | S_B worth / episode (f < 1) | f worth / episode (f ≥ 1) | actual PLACEMENT df / episode |
|---|---|---|---|---|---|---|
| T3 | teacher | 1.16 | 4.04 | .058 | .19 | .002 |
| T3 | cs3 | 1.28 | 2.04 | .045 | .06 | .003 |
| T4 | teacher | 0.72 | 5.72 | .046 | .39 | .005 |
| T4 | cs3 | 1.90 | 3.76 | .052 | .19 | .086 (3 hits) |

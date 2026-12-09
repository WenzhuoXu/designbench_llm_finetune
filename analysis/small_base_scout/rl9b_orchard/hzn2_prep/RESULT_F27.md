# Readout F, parts F2–F7 (coordinator 12-08 19:50)

Same episode sets and per-decision table as F0/F1 (`RESULT_F01.md`).

**Code**
- `readout_f.py` (agg): F2, F3, F6.
- `readout_f45.py`: F4, F5.
- `readout_f7.py`: F7.

**Tables**
- `out/f/f_f236.md`
- `out/f/f_f45.md`
- `out/f/f_f7.md` and `f_f7.json`

**Conventions**
- "improve" = feasible incumbent; "repair" = infeasible incumbent.
- Gain per hit:
  - improve: df, against the record witness on held-out and the train-style witness on train;
  - repair: r.
- \* = a cell under 30 calls (F7: under 10 groups).

## F2: SIZING step size

**Step definitions.** Per decision, the median over its SIZING leaves:
- T1, T3, T4: |ln(new/old)|.
- T2: |Δ| / max(|old|, .02).

**Terciles.** Cut points per family over the compared policies:

| family | train cuts | held-out cuts |
|---|---|---|
| T1 | .159 / .631 | .122 / .600 |
| T2 | .064 / .156 | .052 / .145 |
| T3 | .056 / .128 | .059 / .136 |
| T4 | .059 / .288 | .085 / .405 |

1. **Small steps hit more often; large steps gain more per hit.** This holds in every family on train, for both teacher and cs3 (improve; tercile 1 → 3):

   | family | policy | hit, t1 → t3 | gain per hit, t1 → t3 |
   |---|---|---|---|
   | T1 | teacher | .43 → .21 | .36 → 1.29 |
   | T1 | cs3 | .42 → .10 | .55 → 1.34 |
   | T2 | teacher | .61 → .42 | .040 → .092 |
   | T2 | cs3 | .56 → .36 | .050 → .105 |
   | T3 | teacher | .49 → .37 | .14 → .20 |
   | T3 | cs3 | .43 → .29 | .16 → .24 |
   | T4 | teacher | .62 → .51 | .024 → .29 |
   | T4 | cs3 | .54 → .44 | .027 → .23 |

2. **Teacher vs cs3 median step (train, improve):**

   | family | teacher | cs3 |
   |---|---|---|
   | T1 | .24 | .18 |
   | T2 | .095 | .094 |
   | T3 | .079 | .090 |
   | T4 | .095 | .190 |

   - In T4, cs3's steps are twice the teacher's.
   - Steps shrink over the episode for both. T4 teacher by band: .63 / .38 / .15 / .04. T4 cs3: .69 / .52 / .29 / .12.
   - Repair steps are much larger: T1 about .83–.85; T4 about 2.1–2.3 (spreader / k jumps).

3. **Held-out median step (improve), cs3 / g40 / g32 / 27B:**

   | family | cs3 | g40 | g32 | 27B |
   |---|---|---|---|---|
   | T1 | .30 | .25 | .24 | .15 |
   | T2 | .124 | .097 | .087 | .043 |
   | T3 | .084 | .118 | .078 | .092 |
   | T4 | .32 | .27 | .22 | .07 |

   - The RL arms step smaller than cs3, except g40 on T3. 27B steps smallest.
   - g40 on T3 hits more in every tercile than cs3: .72 / .55 / .42 vs .55 / .29 / .24.

## F3: use of feedback (improve unless stated)

### (a) After a hit

The next call either repeats the same element in the same direction, or switches.

| family | policy | repeat share | repeat hit | switch: other element, same class | switch: other class |
|---|---|---|---|---|---|
| T1 | teacher | .43 | .52 | .21 | – |
| T1 | cs3 | .48 | .46 | .19 | – |
| T2 | teacher | .59 | .68 | .34 (reverse .44) | – |
| T2 | cs3 | .62 | .66 | .30 (reverse .40) | – |
| T3 | teacher | .12 | .45 | .35 (.55 of next calls) | .05 (.28 of next calls) |
| T3 | cs3 | .12 | .33 | .23 | .10 |
| T4 | teacher | .44 | .53 | .55 | .19 |
| T4 | cs3 | .40 | .53 | .50 | .23 |

- In T1, T2 and T4, repeating after a hit gives the highest next-call hit rate.
- In T3, both policies mostly switch away after a hit. Switching class after a hit almost never pays in T3 (.05 / .10).
- Held-out:
  - 27B repeats most after a hit: T1 .56 (hit .69), T4 .45.
  - g40 in T3 switches class after a hit .37 of the time, with hit .19.

### (b) After a no-gain call

| family | most common next move | its hit rate | best-hitting next move |
|---|---|---|---|
| T1 | change element (.50–.59) | .15–.26 | repeat, .25–.40 |
| T2 | reverse (.28–.49) | .35–.48 | about even across categories |
| T3 | change class (.27–.29 train) | .19–.20 (lowest) | change element, .44–.51 |
| T4 | repeat (.36) | .53–.54 (highest) | repeat; change class (.28–.31) hits .31–.37 |

- g40 on T3 changes class after a miss .40 of the time, with hit .42; cs3 does so .18, with hit .16.

### (c) Repeats of evaluated designs

- No exact repeat is ever charged: the harness answers it from the record. Zero in every cell.
- Uncharged revisits per episode:
  - 27B: T4 27.6, T1 8.1, T3 4.2;
  - teacher T4 3.7; cs3 T4 2.5;
  - every other cell under 2.5.
- Near repeats (every numeric leaf within 1% of an evaluated design), charged, per episode:
  - 27B: T1 5.9, T4 4.6, T2 3.2;
  - teacher T4 4.1; g32 T4 3.4; cs3 T4 2.1, T1 1.8;
  - every other cell 1.8 or less.

### (d) Longest no-gain run per episode (median)

| family | range across policies | notes |
|---|---|---|
| T1 | 7–10 | |
| T2 | 4–6.5 | 27B 4.0 |
| T3 | 5–7.5 | g40 5.0 |
| T4 | 6–11.5 | g32 11.5 |

What ends the longest run:
- T1–T3: a SIZING hit in 76–100% of episodes.
- T4 is more mixed:
  - teacher: SIZING 38 / 50;
  - cs3: SIZING 25, MULTI 9, budget end 8;
  - g40: SIZING 7, STRUCTURE 3.

## F4: targeting (only elements the stored result names)

**What is stored per family:**
- **T3:** the per-member table, with FOS_yield and FOS_buckl for every installed member (the table the model sees). It also stores the maximum-deflection node.
- **T4:** the Tj_<component> constraints and the per-region maximum temperature.
- **T1, T2: not stored.** Their results name specs (gain, PM; CL, CM). T1 also stores per-device operating points. Neither names a binding element, and none is derived here.

**Reference rate (ref).** The chance of including the element when changing k of n elements at random.

### T3, member changes

**Repair**
- The call includes the worst (lowest-FOS) member: .83–.85 on train (ref .10); .74–1.00 on held-out.
- .68–.71 of the changed members are failing, while .06 of all members fail.
- Hit rate, including vs not including the worst member: .24 vs .17 (cs3); .33 vs .25 (teacher).

**Improve**
- The call includes the binding member .30–.40 of the time (ref .05–.10).
- Hit rate when it does: .39–.64, vs .23–.41 when it does not, for every policy.
- Shrunk members have median FOS 2.5–3.2 and grown members about 1.5, against 2.0–2.2 for all members. The policies shrink slack members and grow the binding ones.

**Joint moves**
- On train they move the maximum-deflection node .59–.65 of the time, against a reference of .59–.73. That is chance level.
- Their hit rate is about 0.

### T4

- Tj is the binding constraint in 97–100% of calls.
- **Component moves on the worst-Tj component:**
  - repair .90–.96 (ref .85–.86: few movable parts);
  - improve .67–.77 (ref .40–.46);
  - hit rate low either way: .08–.20 in improve.
- **Region changes on the hottest region:**
  - repair .71–.81 (ref .25–.28); improve .40–.52 (ref .11–.12);
  - not hitting more often: cs3 .41 vs .51 for other regions, teacher .54 vs .56.
- **Held-out arms, improve, hottest region:** cs3 .25, g40 .31, g32 .31, 27B .43.

## F5: end designs vs start and witness designs

**End design** = best feasible design within B.

**Feasible ends:** every episode, except:
- T1 train: cs3 43/50, teacher 47/50;
- T4 held-out: cs3 9/10.

**Share of design dimensions changed from the start:**

| family | end designs | better witness |
|---|---|---|
| T1 | .19–.42 | .78–.81 |
| T3 | .19–.25 | .46–.50 |
| T4 | .28–.40 | .41–.62 |
| T2 | every coefficient | every coefficient |

**T3 materials.** Median member counts:

| design | Al | Ti | S355 | installed |
|---|---|---|---|---|
| end | 60–72.5 | 4.5–7.5 | 0 | 68–77 (g40 68, g32 71.5) |
| start | 67.5–72.5 | 0–1.5 | 0 | 68–77 |
| better witness | 5.5–18.5 | 33.5–36 | 1–13 | 55–59 |
| ordinary witness | 29–38 | 36–38.5 | 0 | |

- The policies keep the start's aluminium and its topology.
- The better witness is titanium-heavy, removes 9–22 members, and moves 19.5–24.5 joint-axes. Joint-axes moved by the end designs: teacher 10, cs3 1–4, 27B 0.

**T4**
- Train: the start has no sheets. End designs: 0 sheets and 1 filled region. Better witness: 6.5 sheets (4 Al). Ordinary witness: 20 Al sheets.
- Held-out: the start has 10–20 sheets. End designs: 0–5. Better (record) witness: 0 sheets and 2 copper-filled regions.

**Parameters at bound** (T1, T3, T4 positions; T2 has no grammar bounds)
- Similar for end and witness designs.
- T3 end designs: R_MAX 3–5.5 (start 4.5–7.5), R_MIN 0–3.5 (better witness 2–8).

**T2 distance** (mean |Δ| per coefficient, chord). End → better vs start → better: teacher .073 vs .077, cs3 train .072 vs .077, cs3 held-out .077 vs .074, g40 .071, g32 .069, 27B .047 vs .074. Only 27B ends clearly nearer the better witness than its start.

## F6: gains at or past the train-style witness (f ≥ 1)

Share of summed df at f ≥ 1, by class:
- **T1, T2:** all SIZING.
- **T3:** SIZING 97–100% for every policy (g40 91%).
- **T4:**

  | policy | SIZING | STRUCTURE | other |
  |---|---|---|---|
  | teacher | .63 | .19 (hit .70, df/hit +.35) | MULTI .17 |
  | cs3 | .76 | .14 | PLACEMENT .07 (from about 4 hits at 2%) |
  | held-out arms | .48–.72 | .12–.21 | MULTI .04–.34 (27B .34) |

**PLACEMENT at f ≥ 1:**
- T4 hit .01–.03.
- T3 MOVE_JOINT hit .00–.01 for teacher and cs3 on train. g40 on held-out reaches .21, from 14 calls.

**Summed df at f ≥ 1, train (teacher / cs3):**

| family | teacher | cs3 |
|---|---|---|
| T4 | 90.8 | 56.9 |
| T3 | 55.5 | 29.6 |
| T2 | 12.9 | 9.1 |
| T1 | 87.4 | 125.7 |

## F7: hzn1 own-sibling groups (cs3, train problems)

**Groups.**
- 100 of 100 groups are complete. 72 qualify: their 4 first actions carry more than one label (class, with SIZING split by tercile).
- First-action labels over the 400 siblings: SIZING t3 128, t1 97, t2 75; PLACEMENT 39; MULTI 31; STRUCTURE 16; NONE 8; SELECTION 3.
- Every family × phase cell has 10 qualifying groups or fewer (T3 f ≥ 1 has 10). Per family × phase readings are therefore too small, except T3 f ≥ 1. The pooled cells:

**Repair (23 groups)**
- The larger-step SIZING sibling beats the smaller-step one at v2: r +.081 (se .038), qS +.072 (.035), 15 groups.
- The difference is gone by v5 (r +.002) and v8 (+.011).
- A SIZING t1 first action trails its siblings: r v2 −.145 (.045), 9 groups (too small).

**Improve, f < 1 (25 groups)**
- No contrast exceeds 2 se at any k.

**Improve, f ≥ 1 (24 groups)**
- Every contrast is |d| ≤ .006 in r.
- qS is exactly 0 for every sibling there: the score q does not rise past the better witness. qS cannot separate first actions at f ≥ 1.

**All phases (72 groups)**
- SIZING t1 trails its siblings at v2: r −.050 (.020), 29 groups. The gap closes by v5 (−.010, .012).
- No class contrast exceeds 2 se at v5 or v8.

**Per family (all phases pooled)**
- T2 (17 groups): highest − lowest tercile, r v2 +.057 (.033).
- T3 (21 groups): t1 vs siblings, r v2 −.112 (.053), 6 groups (too small).

## What the stored files cannot give

- F4 for T1 and T2: no binding element is stored.
- F7 per family × phase: cells under 10 groups. hzn1 holds cs3 only, on train problems; no held-out or RL-arm sibling groups exist.
- F7 qS at f ≥ 1: zero by construction (see above).
- F5 at-bound counts for T2: its grammar has no coefficient bounds.

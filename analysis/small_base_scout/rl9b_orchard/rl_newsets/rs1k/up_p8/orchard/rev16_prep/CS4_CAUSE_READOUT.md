# cs4: why T1pub held-out fell below cs3 (stored records, 2026-12-27)

Sources: held-out episodes of cs4, cs3, fcr1g17 (12 T1pub, 30 T3 each), the same 12 T1pub episodes of 14 other stored
checkpoints, and the training rows of cs3 round 3, lab27 step 8 and cs4. No new run. Scripts: `cs4_cause/`. Counts are of
simulator readings and of executed edits; quotes are verbatim.

"nv" = number of the 11 specs a design violates. "Tree best" = lowest nv reached so far in the episode. "Own" = written by a
9B checkpoint. "Easy three" = Fan_SMC, Peng_ACBC, Peng_IAC (Sau_CFCC is feasible in few episodes of any checkpoint).

## Findings

1. **The loss is in the search before the first feasible design, in both halves of it.** On the easy three cs4 needs 11.4 calls
   to come down to one violated spec (cs3 7.8, 14 RL checkpoints 8.1), and from there each move turns feasible with
   probability .057 (cs3 .085, RL checkpoints .169). All nine cs4 episodes reach one violated spec; three never cross.
2. **What differs in the moves is damage and return, not size or thought length.** From designs with at most two violations,
   .56 of cs4's moves break a spec that was met (cs3 .37, RL checkpoints .37). .35 of its moves start from a design worse than
   the best in the tree (cs3 .08, RL checkpoints .22). Multi-parameter moves (.54) and think length (2,830) equal those of the
   RL checkpoints, which cross well.
3. **The own repair rows hold only moves that turned out well, and cs4 copied their form without their result.** 60 % of them
   end feasible, 10 % break a met spec, 3 % raise nv; in cs3's rows these are 9 %, 38 % and 22 %. Three quarters of the own tokens
   start with the tree already at one violated spec. That success comes from selection (8,671 of 38,334 sessions cross cleanly, at
   most two kept per state). On held-out circuits cs4 has the writers' multi-parameter moves and long thoughts and a third of
   their crossing rate.
4. **cs4 is also not cs3 plus own rows.** cs3 is three passes from the base model (22,751 row passes, 1,423 steps). cs4 is one
   pass (26,361 rows, 1,648 steps) without the 6,236 distinct rows of rounds 1-2, which are no longer on disk.
5. **T3 part (b) is a separate, similar case.** The mass excess sits in the six episodes where cs3's final design has moved
   joints and cs4's does not (mass ratio 1.18; 1.01-1.02 elsewhere). cs4 tries the joint move more often and drops it after one
   reading.

The records support 3 and 4 as the two candidate causes and do not separate them. The link from either to the held-out loss is an
inference.

## 1. T1pub episodes

### 1.1 First feasible call

| circuit | seed | cs4 | cs3 | fcr1g17 |
|---|---|---|---|---|
| Fan_SMC | 0 / 1 / 2 | none / 12 / 20 | 14 / none / 18 | 37 / 6 / 8 |
| Peng_ACBC | 0 / 1 / 2 | none / none / 17 | 19 / 13 / 8 | 25 / 9 / 32 |
| Peng_IAC | 0 / 1 / 2 | 7 / 20 / 14 | 9 / 11 / 11 | 6 / 11 / 11 |
| Sau_CFCC | 0 / 1 / 2 | none / none / none | none / none / 35 | none / none / none |
| feasible of 12 | | 6 | 9 | 9 |

Same 12 episodes in all other stored checkpoints: 6 (cbd1), 8, 8, 9 (eight checkpoints), 10, 10, 10. On the easy three: cs4 6 of 9, cs3 8 of 9,
lab27 step 8 9 of 9, the RL checkpoints 121 of 126. cs4 against cs3 alone rests on three episodes net; cs4 against the whole
lineage does not (the only other checkpoint at 6 of 9 is cbd1).

### 1.2 Two halves of the search (easy three)

| | cs4 | cs3 | lab27 step 8 | RL checkpoints (126 episodes) |
|---|---|---|---|---|
| first call with nv <= 2, mean | 7.6 | 4.7 | 5.2 | 5.0 |
| first call with nv <= 1, mean | 11.4 | 7.8 | 7.8 | 8.1 |
| moves spent at tree best 1, per episode | 11.8 | 7.9 | 6.0 | 4.5 |
| feasible per move at tree best 1 | .057 | .085 | .130 | .169 |
| improves per move at tree best 2 | .175 | .267 | .267 | .232 |
| breaks a met spec, parent nv <= 2 | .56 | .37 | .43 | .37 |
| breaks two or more, parent nv <= 2 | .20 | .01 | .14 | .10 |
| parent worse than the tree's best | .35 | .08 | .20 | .22 |
| more than one parameter changed | .54 | .28 | .35 | .54 |
| four or more parameters changed | .18 | .03 | .04 | .19 |
| think tokens, median | 2,830 | 1,840 | 922 | 2,998 |

All 12 episodes: cs4 makes 14.5 moves per episode from designs with three or more violations (cs3 7.4, fcr1g17 10.1). From a
two-violation parent nv rises in .47 of moves (cs3 .12, fcr1g17 .28).

**Specs that stay violated** (share of evaluated designs): cs4 Ts .77, vos_abs .65, PSRR+ .51, CMRR .42, PM_min .36; cs3 Ts .68,
vos_abs .58, PSRR+ .35, CMRR .33, PM_min .36. Same order; the excess is PSRR+, CMRR and Ts.

**Levers** (share of changed parameters): cs4 raises m .31, raises W .23, C up .12, C down .12; cs3 .22, .21, .20, .17. cs4 uses the
compensation capacitors less. Bias-current moves: .19 of cs4's, .14 of cs3's, .17 of the RL checkpoints'.

**Refusals and revisits** before feasible: cs4 3 refused, 7 revisits, 1 divergence in 326 solves; cs3 7 and 5 in 251. Not a factor.

### 1.3 The four pairs that differ

**Fan_SMC s0 (cs3 only).** cs3 finds one lever and repeats it: input pair m 4 -> 8 -> 12 -> 20 with C0 24 -> 30 -> 45, nv 4, 2, 2, 0.
> "Only PSRR+ (56 dB) and CMRR (59 dB) fail now. Increasing the input-pair multiplier has monotonically improved all three, so I'll push further." (call 14, 84 think tokens)

cs4 lowers the bias to 15 uA in call 1, is at one violated spec (Ts, output frozen) in call 4, and then walks the bias through 40,
25, 19, 33, 38, 21, 40 and 30 uA. nv goes 1, 1, 5, 2, 2, 1, 5, 2, 5, 5, 3. Call 21 settles (Ts .477 us) with four other specs failing, and the later calls trade
the two sets against each other. It returns to one violated spec in calls 9, 16 and 40 and never crosses.

**Peng_ACBC s0 (cs3 only).** cs3 narrows the mirrors, then raises one multiplier step by step (gm1 m 10 to 90) and crosses at call 19.
cs4 makes everything large in call 1 at 40 uA, has only vos_abs left at call 13 (1.12 mV against .5) and stays there for 27
calls, vos_abs between .89 and 1.13 mV in most of them. Eight of those calls bisect a sign change that is
not in the readings, first in output-stage size (23-26, where the offset is -1.11 mV at m 40, 55, 70, 80 and 100 alike), then in
the bias (31-33, 37):
> "vos sign flips between bias 32 (−1.058) and bias 40 (+1.11), so crossing through zero lies near bias ≈36–38." (call 32)

The printed offset is negative at every one of these bias values (-1.058, -1.09, -1.103, -1.11). The prompt shows a recent design by its
full reading, with the signed offset (-1.11 mV), and an older one by its one-line summary, with vos_abs (1.11). The model reads
the two forms as two signs. The offset does turn positive in calls 16 and 28 (larger gm2 and gm4: +1.08 and +1.74 mV) and 20 (small mirrors: +62 mV). cs4
records call 16 as
> "one of the few moves that even reduced offset (1.12→1.08)" (call 28)

and does not try a size in between. The two display forms are the same for every checkpoint, so they do not explain cs4 against
cs3.

**Peng_ACBC s1 (cs3 only).** cs3's first call is one edit, bias to 4 uA, and it leaves one violated spec:
> "a clean single-variable sweep is the most efficient first probe"

cs4 widens all signal devices, raises the bias to 40 uA (vos_abs 75.9 mV) and spends 34 calls at five to seven violations. It calls PSRR+
"structurally unreachable". Lowering the bias to 12 uA at call 36 takes it to 9 of 11 specs and then to one violated spec, Ts, when the
budget ends.

Over all stored checkpoints a first call that raises the bias on this circuit leaves 6.6 violated specs on average (28 episodes), one that keeps
it 4.5 (20). The RL checkpoints make that first call too and still cross, so the start alone does not decide it.

**Sau_CFCC s2 (cs3 only).** cs3 reaches one violated spec (PM_max) at call 31 and lowers C0 11.75 -> 11.2 -> 10.6 -> 9.7 -> 8.5, nothing
else, feasible at 35. cs4 has PM_max and Ts left from call 25 and changes output-stage m, L, C0 and bias together to the end;
PM moves between 93 and 101 degrees while Ts never registers.

**Fan_SMC s1 (cs4 only).** cs4 enlarges the output stage at call 6 (Ts passes), then input pair with C0, then bias 40 -> 25 at call 12.
> "Design #11 is very close — only PSRR+ (−56.4) fails, with PM 72°, Ts 0.21 us and good margins everywhere."

cs3 stays at one or two violated specs (PM_min, Ts) to the end. cs4 can close with one directed move; it does so less often.

## 2. Corpus, analog repair

### 2.1 What was in it

Supervised tokens, millions (share of the corpus):

| | cs3 round 3 | lab27 step 8 | cs4 |
|---|---|---|---|
| whole corpus | 39.7 | 34.3 | 67.7 |
| T1 (first formulation, 3 specs), Flash | 10.6 (.267) | 4.4 (.128) | 9.4 (.138) |
| T1pub, teachers | 0 | 9.8 (.286) | 2.3 (.034) |
| T1pub, own | 0 | 0 | 11.0 (.162) |
| T1s, own | 0 | 0 | .7 (.010) |
| analog rows that start with no feasible design | 4.3 (.107) | 9.1 (.265) | 14.1 (.208) |

The last line for cs4 is 5,158 rows: own archive 3,377, own fresh 114, T1s 225, T1 Flash 947, T1pub teachers 495. lab27 step 8 held
each T1pub row four times; cs4 keeps identical rows once, which takes the teachers' T1pub repair share from 20.0 % to 2.4 %.

Training passes behind each model:

| | start | row passes | steps | distinct rows not in cs4 |
|---|---|---|---|---|
| cs3 | base, rounds 1, 2, 3 | 2,937 + 6,236 + 13,578 | 184 + 390 + 849 | the 6,236 of rounds 1-2 (1,559 per family) and 478 T1, T1pub and T3 rows of round 3 and lab27 step 8, mostly for wrong arithmetic |
| cs4 | base | 26,361 | 1,648 | |

(Rounds 1-2: STAGE15_INVENTORY.md section 5, FACTS_20261207.md; their files are not on disk. Round 3 has no row of round 2.)

### 2.2 How the own paths were selected

T1pub repair: 37,182 archived and 1,152 fresh 9B sessions; 8,671 reach hand-off cleanly; 1,394 fall under the stored return and 421
fail the arithmetic check. Each is cut at its first feasible design; at most two paths per state are kept. Result 2,083 T1pub paths from 1,172 states, plus 76
T1s paths. **Every kept path goes from infeasible to feasible (100 %).** 1,199 of the 2,083 are one move long, 557 two moves.
1,523 start with the tree already at one violated spec and 193 start within the first five calls.

### 2.3 What the taught move does

Rows that start with no feasible design:

| | cs3 T1 | lab27 step 8 T1pub | cs4 teachers T1pub | cs4 own T1pub |
|---|---|---|---|---|
| ends feasible | .090 | .139 | .138 | **.598** |
| nv falls / equal / rises | .22 / .56 / .22 | .47 / .37 / .16 | | .77 / .20 / **.03** |
| breaks a met spec, parent nv <= 2 | .38 | .28 | | **.10** |
| violated specs of the parent 1 / 2 / 3+ | .43 / .43 / .13 | .36 / .35 / .30 | | .59 / .29 / .12 |
| more than one parameter | .35 | .62-.69 | | .54 |
| median size of a change | x2.3 | x2.0-3.0 | x2.0 | x2.0 |
| parent is the newest design | .56 | .57-.62 | | .71 |
| think, characters | 12,600 | 8,800-10,100 | | 5,400 |

The own rows do include late, stuck states: a third of them are at calls 21-40, with failed moves in the prompt, and the target is the
move that crossed. What they do not hold as a target is a move that did not cross within its path: the probe, the partial step, the
detour. Those targets are the teachers', whose rows are whole episodes or windows. The own rows also hold few early or
many-violation states.

Tree best 3 or more: 1.9 % of cs4's tokens (own 1.3, teachers .6), 4.6 % of lab27 step 8's T1pub tokens, 1.0 % of cs3's. First calls: one T1pub row in
cs4; T1 first calls .56 % of tokens against 1.0 % in cs3.

### 2.4 By circuit

Own archive repair rows: NMCF 652, PFC 561, DFCFC1 461, DFCFC2 461, HoiLee 448, Alfio 382, NMCNR 352, Yan 33, Qu 27. The two circuits with few
own successes nearly vanish: lab27 step 8 had 336 rows on Qu and 424 on Yan (with repeats), and .52 of Flash's Qu rows start from four or more
violations. On one-violation parents the open spec is Ts .65, PM_min .17, vos_abs .05, CMRR .02 in the own
rows; cs3's T1 rows know only gain, bandwidth and PM. cs3's T1 circuits and the T1pub circuits differ, so there is no same-circuit
comparison with cs3 round 3.

### 2.5 What the row shows the model

Same system text, state format and three full recent readings in all T1pub sources. Median messages 27-35 in own rows,
43-47 in teacher rows; prompt 10-12 k against 13 k tokens. T1 Flash rows carry an operating-point and a Bode table and three limits; T1pub rows do
not. The only marked difference between sources is think length (own about 1,300-2,000 tokens, 27B 2,600).

## 3. T3 part (b)

### 3.1 Episodes

| after the first feasible design | cs4 | cs3 | fcr1g17 |
|---|---|---|---|
| moves | 1,108 | 1,044 | 1,107 |
| improves the incumbent | .261 | .294 | .316 |
| mean gain when it improves | .0206 | .0228 | .0200 |
| from a feasible parent, stays feasible | .15 | .21 | .21 |
| runs of four or more infeasible designs | .24 | .17 | .18 |
| edits per move, mean; think, median | 6.9; 2,680 | 7.0; 2,656 | 7.1; 3,109 |

Verb mix is the same. The gap opens in calls 6-10 (sum of gains per episode .044 against .072).

**Joint moves.** cs4 moves joints on an unmoved design 94 times (cs3 64) and evaluates nothing further below it in .78 of cases (cs3
.67). Final mass against cs3's:

| final design of cs4 / cs3 | episodes | mass ratio |
|---|---|---|
| joints unmoved / moved | 6 | 1.179 |
| moved / moved | 10 | 1.022 |
| unmoved / unmoved | 11 | 1.011 |
| moved / unmoved | 2 | .942 |

(29 episodes; cs3 has no feasible design in tower 0243 s2.)

Cantilever 0118 s0 (d -.138): cs3 deepens the section in call 1, repairs the overloaded root members in calls 2-4 to a feasible 1,300 kg
(cs4's first feasible design has 1,252 kg), then strips it to 949 kg. cs4 moves the joints in ten calls, each time on an unmoved design:
> "The full-depth move backfired (longer diagonals spiked bay-1 forces)." (call 6)

One attempt is carried on (calls 16-23, 1,248 kg) and dropped because it is heavier than the 1,220 kg incumbent. cs4 then trims the
original geometry against the deflection limit and ends at 1,209 kg. Cantilever 0244 s0 (d -.136) is the same: 977 kg on the
deepened geometry after a feasible step at 1,464 kg, against 1,259 kg.

One cs4 episode (tower 0243 s2) repeats the same already evaluated edit 81 times at call 39 and stops at the 120-decision limit. It costs one
call.

### 3.2 Corpus

| T3 rows with a feasible design in the tree | cs3 round 3 | cs4 Flash | cs4 own |
|---|---|---|---|
| rows | 2,806 | 2,498 | 267 |
| tokens, M (share of corpus) | 10.6 (.267) | 8.2 (.121) | .5 (.008) |
| supervised tokens per row, median | 3,712 | 3,000 | 1,293 |
| moves joints | .16 | .16 | .07 |

The arithmetic rule removes 308 of the 2,806 Flash rows, with somewhat more joint moves (.20) and more tokens per row than the rest.
Own T3 rows are mostly repair (975 of 1,242), and joints move in .05 of those. Over all rounds cs3 made 5,398 T3 row passes, cs4 4,047.

## 4. Cause

**Supported by the episodes.** cs4 is weaker at the steps between a promising design and a finished one: it breaks more met specs, goes
back to worse designs, stays long at one violated spec (T1pub), and drops joint moves after one reading (T3).

**Supported by the corpus, as candidates.** Targets that show such steps, including the ones that do not pay at once, are in the teacher
episodes. Two changes reduced their weight in the same fit:
- the own rows (.47 of the rows, .45 of the tokens) are paths selected for their successful ending;
- the teacher rows got less weight: T1pub repeats collapsed, T1 and T3 shares about halved, and rounds 1-2 of cs3 absent.

That these changes produced the held-out behaviour is an inference from the match between the two; no stored run shows it directly.

**Ruled out as the cause.**
- Too few analog repair tokens: cs4 had 14.1 M against 4.3 M in cs3 round 3, and cs3 had no T1pub row.
- Reply form, refusals or the think budget: valid share .992, at budget .002.
- State presentation in the rows: the same in all T1pub sources.
- Multi-parameter moves or long thoughts by themselves: the RL checkpoints have both and cross at .169 per move.
- One circuit: the lost episodes are on Fan, ACBC and Sau.

**Not measured.**
- Which of the two reductions carries the loss, or how much. No stored fit changes one of them alone. lab27 step 8 (teacher rows only, 9 of 9 on the
  easy three) differs in own rows, in repeats and in starting from cs3.
- Whether one pass from base over this corpus would reach cs3's level without any own rows.
- The effect of dropping cs3's rounds 1-2, and what share of their rows was repair by family.
- Whether the difference to cs3 survives more seeds: -.095 has se .079 over four circuits. The difference to fcr1g17 is -.101 (.044; .068).
- Whether the crossing in Peng_ACBC s0 between designs #13 and #16 (gm2 and gm4 sizes) would meet the other ten specs.

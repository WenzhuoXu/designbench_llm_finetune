# Stage 15 row inventory (stored files only), 2026-12-24

Counts for the gate of STAGE15_GEMINI.md. No model call, no solver call; finishes are read from the stored caches only.
Training problems only (every tree log's header says `split: train`).

**Totals**

- The stored 27B trees give **4,439 ancestor-chain turns** from 1,139 of 1,334 roots. After the design's Gate 3 filter
  (in-basin polishing dropped) **up to 3,876 rows** remain: T4 1,939, T1pub 1,607, T3 330. 387 of the T1pub rows depend on a
  finished value that is not cached.
- **1,369 of the 3,876 (35 %)** closed naturally at or below the cell's cap and would be kept verbatim; 2,507 would be re-drawn.
- Kept share by cell: T1pub improve .72, T1pub repair .47, T3 improve .18, T4 repair .17, T4 improve .16, T3 repair .14.
- T1pub rows come from 9 problems, T3 rows from 48 of the 158 training frames, T4 rows from all 88 boards.
- T2pub: no 27B tree, no Flash training episode, and no training session from fcr1 on is stored; lab27 step 8 holds 246
  T2pub rows written by the 27B.

**Where the files differ from the design text**

| design text | stored files |
|---|---|
| T4: 30-40 % of turns kept verbatim | T4 306 of 1,939 rows (.16); T1pub 1,009 of 1,607 (.63), as the design says (55-65 %) |
| stage-13 collection: 600 roots | 600 on drc, plus 524 finished roots on Orchard with other start states |
| bridge trees as a source of their own | the 737 bridge windows are windows of the Stream 1, Stream 2 and stage-13 trees; they add no tree |
| LoRA r 64, alpha 128 "as behind cs3" | cs3 and lab27 step 8 were trained with alpha 32 |
| T3: 50 trees, 146 train frames | Stream 1 holds 50 T3 trees, Stream 2 a further 23; the training pool has 158 T3 frames |

Path short forms: `R9` = Orchard `/project/community/wxu2/dopt_b1_9b`; `D9` = drc `/home/wxu/dopt_9b`;
`TR` = trace `/trace/scratch/biosimmlab/wxu2/dopt`.

## 1. Stored base-27B trees

| set | roots | source |
|---|---|---|
| Stream 1 | 165 (T4 88, T1pub 27, T3 50) | 129 in `R9/cbd1_s1/s1/roots`, 36 in drc `/storage/wxu/cbd1/s1/roots`; disjoint |
| Stream 2 | 46 (T1pub 20, T3 23, T4 3) | `R9/cbd1_s2/s2/roots` |
| stage-13 roots, drc | 600 | drc `/storage/wxu/sgo1c/s13/roots` |
| stage-13 roots, Orchard | 523 with a window (524 finished, one skipped by the `at_s1_quality` rule; 32 unfinished not counted) | `R9/sgo1_coll/s13/roots` |

Rules used. A window is one beam stage. The gain is the tree's own stored flag for the winning branch. Chain turns are the
ancestors, along the PARENT pointers and after the root's start state, of the first feasible design and of the best new-class
design of every gaining window; a turn on several chains counts once. "Clean" is D = 0 of the stored-cache rule for T4, always
true for a crossing and for T1pub; there is no such stored rule for T3, so T3 gains are all counted as clean. For 4 roots a
finish is not cached; their turns are counted as clean.

| set | start cell | roots | problems | windows | crossed | new-basin gain | gain only inside known classes | roots with a gain | of these clean | chain turns: repair | chain turns: improve | of these clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stream 1 | T4 repair | 41 | 41 | 215 | 41 | 34 | 0 | 41 | 41 | 73 | 437 | 506 |
| Stream 1 | T4 improve | 47 | 47 | 257 | - | 46 | 0 | 46 | 46 | 0 | 640 | 636 |
| Stream 1 | T1pub repair | 27 | 9 | 180 | 26 | 24 | 0 | 26 | 26 | 217 | 341 | 558 |
| Stream 1 | T3 repair | 38 | 38 | 165 | 38 | 23 | 1 | 38 | 38 | 135 | 193 | 328 |
| Stream 1 | T3 improve | 12 | 12 | 30 | - | 9 | 0 | 9 | 9 | 0 | 51 | 51 |
| Stream 2 | T4 improve | 3 | 3 | 3 | - | 3 | 0 | 3 | 3 | 0 | 8 | 8 |
| Stream 2 | T1pub repair | 20 | 8 | 20 | 4 | 0 | 0 | 4 | 4 | 11 | 0 | 11 |
| Stream 2 | T3 improve | 23 | 20 | 23 | - | 9 | 2 | 9 | 9 | 0 | 26 | 26 |
| s13 Orchard | T4 repair | 165 | 32 | 165 | 150 | 0 | 0 | 150 | 150 | 195 | 0 | 195 |
| s13 Orchard | T4 improve | 172 | 83 | 172 | - | 165 | 0 | 165 | 164 | 0 | 408 | 404 |
| s13 Orchard | T1pub repair | 95 | 9 | 95 | 63 | 0 | 0 | 63 | 63 | 129 | 0 | 129 |
| s13 Orchard | T1pub improve | 91 | 9 | 91 | - | 86 | 0 | 86 | 86 | 0 | 314 | 314 |
| s13 drc | T4 repair | 62 | 23 | 62 | 57 | 0 | 0 | 57 | 57 | 84 | 0 | 84 |
| s13 drc | T4 improve | 210 | 75 | 210 | - | 201 | 0 | 201 | 199 | 0 | 518 | 515 |
| s13 drc | T1pub repair | 211 | 9 | 211 | 126 | 0 | 0 | 126 | 126 | 234 | 0 | 234 |
| s13 drc | T1pub improve | 117 | 9 | 117 | - | 115 | 0 | 115 | 115 | 0 | 425 | 425 |

Stream 1 repair roots start at design0 and go on into the improve phase, so they give turns of both phases. "Gain only inside
known classes" roots give no improve row.

Chain turns by the phase of the turn's own state:

| cell of the turn | Stream 1 | Stream 2 | s13 Orchard | s13 drc | all | problems | of these clean | all, plus chains of gaining branches that did not win |
|---|---|---|---|---|---|---|---|---|
| T4 repair | 73 | 0 | 195 | 84 | 352 | 41 | 352 | 1041 |
| T4 improve | 1077 | 8 | 408 | 518 | 2011 | 88 | 1996 | 4254 |
| T1pub repair | 217 | 11 | 129 | 234 | 591 | 9 | 591 | 1228 |
| T1pub improve | 341 | 0 | 314 | 425 | 1080 | 9 | 1080 | 2626 |
| T3 repair | 135 | 0 | 0 | 0 | 135 | 38 | 135 | 187 |
| T3 improve | 244 | 26 | 0 | 0 | 270 | 35 | 270 | 415 |
| all | 2087 | 45 | 1046 | 1261 | 4439 |  | 4424 | 9751 |

- The last column adds the chains of branches that also gained but were not the window's winner.
- 1,030 of the 1,080 T1pub improve turns lie in a window whose end design changes a multiplier or at least two parameters.
- Chain length per winning window: T4 crossing 1-3 turns; T1pub crossing 1-21, 145 of 219 with 1 or 2 turns.

Chain turns by position in their window (windows are 4 calls on T4 and T3, 6 on T1pub):

| set | cell of the turn | 1 | 2 | 3 | 4 | 5 | 6 | all |
|---|---|---|---|---|---|---|---|---|
| Stream 1 | T4 repair | 23 | 30 | 14 | 6 | 0 | 0 | 73 |
| Stream 1 | T4 improve | 277 | 267 | 267 | 266 | 0 | 0 | 1077 |
| Stream 1 | T1pub repair | 50 | 38 | 38 | 32 | 28 | 31 | 217 |
| Stream 1 | T1pub improve | 53 | 49 | 61 | 66 | 53 | 59 | 341 |
| Stream 1 | T3 repair | 41 | 40 | 29 | 25 | 0 | 0 | 135 |
| Stream 1 | T3 improve | 60 | 60 | 61 | 63 | 0 | 0 | 244 |
| Stream 2 | T4 improve | 2 | 3 | 2 | 1 | 0 | 0 | 8 |
| Stream 2 | T1pub repair | 3 | 2 | 1 | 1 | 2 | 2 | 11 |
| Stream 2 | T3 improve | 8 | 6 | 6 | 6 | 0 | 0 | 26 |
| stage-13 roots (both) | T4 repair | 185 | 70 | 21 | 3 | 0 | 0 | 279 |
| stage-13 roots (both) | T4 improve | 260 | 259 | 238 | 169 | 0 | 0 | 926 |
| stage-13 roots (both) | T1pub repair | 135 | 97 | 61 | 40 | 21 | 9 | 363 |
| stage-13 roots (both) | T1pub improve | 145 | 130 | 134 | 120 | 108 | 102 | 739 |

Stage-14 bridge windows (`R9/gpk1_build/x1/turns.jsonl`, 737 admitted start states; those on the winning
trajectory are already in the counts above, the others are in the last column of the phase table; windows of one root can share
turns):

| cell | admitted windows | problems | roots | windows with a chain here | chain turns | of these on the winning trajectory | kept verbatim |
|---|---|---|---|---|---|---|---|
| T4 repair | 112 | 38 | 112 | 112 | 172 | 146 | 22 |
| T4 improve | 422 | 87 | 167 | 422 | 1061 | 1000 | 103 |
| T1pub repair | 66 | 9 | 66 | 66 | 145 | 140 | 65 |
| T1pub improve | 137 | 9 | 76 | 136 | 462 | 344 | 300 |

One T1pub improve window has no chain turn of its own under the rule above.

### Chain turns after the design's Gate 3 filter

Gate 3 also drops in-basin polishing, so the chain counts above are not yet the row counts. The same rules as
`cbd1_prep/cbd_gates.py`, applied to the chain turns of the winning trajectories:

| cell | chain turns | advance | cross | post | class | backtrack | bundle | one parameter, O raised | one parameter, O not cached | polish (dropped) | rows after the filter | of these kept verbatim | to re-draw | problems |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T4 repair | 352 | 104 | 248 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 352 | 59 (0.17) | 293 | 41 |
| T4 improve | 2011 | 0 | 0 | 274 | 1226 | 87 | 0 | 0 | 0 | 424 | 1587 | 247 (0.16) | 1340 | 88 |
| T1pub repair | 591 | 372 | 219 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 591 | 280 (0.47) | 311 | 9 |
| T1pub improve | 1080 | 0 | 0 | 159 | 106 | 3 | 333 | 28 | 387 | 64 | 1016 | 729 (0.72) | 287 | 9 |
| T3 repair | 135 | 97 | 38 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 135 | 19 (0.14) | 116 | 38 |
| T3 improve | 270 | 0 | 0 | 137 | 55 | 3 | 0 | 0 | 0 | 75 | 195 | 35 (0.18) | 160 | 35 |

- The filter leaves **3,876 rows**, of which 1,369 (35 %) are kept verbatim and 2,507 would be re-drawn; 1,229 (32 %) ended at
  the think budget.
- 387 T1pub improve turns change one parameter at the same multipliers. They pass only if the finished value rose, and that value
  is not in the tree caches for the design or its parent. Without them the total is 3,489 rows, 1,082 kept verbatim.
- The design names advance, cross, post, class and backtrack. "Bundle" (two or more T1pub parameters in one turn) and "one
  parameter" are the T1pub rules of `cbd_gates.py`. The five named labels alone give 3,128 rows, 808 kept verbatim.
- The design's deduplication and its choice of one winner per problem are not applied.

The same rows by set, call index of the start state and think length:

| cell | Stream 1 | Stream 2 | stage-13 roots, Orchard | stage-13 roots, drc | all | call 0 | call 1-4 | call 5-10 | call 11-20 | call 21-40 | think q25 / q50 / q75 | ended at the budget |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T4 repair | 73 | 0 | 195 | 84 | 352 | 23 | 161 | 92 | 65 | 11 | 5728 / 8000 / 8000 | 187 (0.53) |
| T4 improve | 753 | 5 | 356 | 473 | 1587 | 35 | 267 | 667 | 450 | 168 | 4512 / 6775 / 8000 | 576 (0.36) |
| T1pub repair | 217 | 11 | 129 | 234 | 591 | 18 | 70 | 118 | 249 | 136 | 3106 / 5215 / 8000 | 149 (0.25) |
| T1pub improve | 318 | 0 | 296 | 402 | 1016 | 0 | 8 | 98 | 390 | 520 | 2024 / 3442 / 5435 | 94 (0.09) |
| T3 repair | 135 | 0 | 0 | 0 | 135 | 24 | 76 | 21 | 11 | 3 | 8000 / 8000 / 8000 | 102 (0.76) |
| T3 improve | 179 | 16 | 0 | 0 | 195 | 4 | 37 | 66 | 54 | 34 | 6195 / 8000 / 8000 | 121 (0.62) |

Cross-check with `R9/cbd1_s4/turns.jsonl`, the stage-12 extraction of Stream 1 with the same filter (1,241 turns): 1,237 are in this
count. Of the other 850 Stream 1 chain turns here, 412 are polishing, 312 are in 22 roots that gave no turn there, and 126 are
further rows in the shared roots.

## 2. Think length of the chain turns

All chain turns of the winning trajectories, before the Gate 3 filter (as ordered); the filtered shares are in item 1.

Cap = min(6,400, q75 of fcr1g17's own naturally closed replies in that cell). Source: `R9/fcr1/rollouts_gpg/step00018` (written
by update 17's weights; reproduces the family values in `R9/cbd1_s4/lcap.json`). That step has no T1pub improve reply; its cap
comes from the first replies of `R9/sgo1/rollouts_sgo/step00001` and `R9/sgo1L/rollouts_sgo/step00001` (32 replies, all closed).

| cell of the turn | set | chain turns | think q25 / q50 / q75 | same, naturally closed only | ended at the think budget | cap | kept verbatim | to re-draw | problems with a kept turn |
|---|---|---|---|---|---|---|---|---|---|
| T4 repair | Stream 1 | 73 | 7011 / 8000 / 8000 | 5490 / 6348 / 6855 | 51 (0.70) | 5162 | 3 (0.04) | 70 | 3 |
| T4 repair | stage-13 roots, Orchard | 195 | 5768 / 8000 / 8000 | 4658 / 5695 / 6937 | 100 (0.51) | 5162 | 32 (0.16) | 163 | 16 |
| T4 repair | stage-13 roots, drc | 84 | 5009 / 7442 / 8000 | 3470 / 5160 / 6166 | 36 (0.43) | 5162 | 24 (0.29) | 60 | 12 |
| T4 repair | all | 352 | 5728 / 8000 / 8000 | 4525 / 5626 / 6855 | 187 (0.53) | 5162 | 59 (0.17) | 293 | 23 |
| T4 improve | Stream 1 | 1077 | 5291 / 7231 / 8000 | 4508 / 5790 / 6906 | 417 (0.39) | 3448 | 79 (0.07) | 998 | 42 |
| T4 improve | Stream 2 | 8 | 3462 / 5776 / 7597 | 2654 / 4097 / 6500 | 2 (0.25) | 3448 | 2 (0.25) | 6 | 1 |
| T4 improve | stage-13 roots, Orchard | 408 | 3187 / 5220 / 8000 | 2704 / 4201 / 5670 | 108 (0.26) | 3448 | 118 (0.29) | 290 | 50 |
| T4 improve | stage-13 roots, drc | 518 | 3368 / 5568 / 8000 | 2860 / 4362 / 6003 | 137 (0.26) | 3448 | 133 (0.26) | 385 | 44 |
| T4 improve | all | 2011 | 4342 / 6487 / 8000 | 3470 / 5068 / 6500 | 664 (0.33) | 3448 | 332 (0.17) | 1679 | 77 |
| T1pub repair | Stream 1 | 217 | 5132 / 7410 / 8000 | 3805 / 5424 / 6644 | 99 (0.46) | 4847 | 47 (0.22) | 170 | 9 |
| T1pub repair | Stream 2 | 11 | 3223 / 4308 / 5268 | 3074 / 4227 / 4938 | 1 (0.09) | 4847 | 7 (0.64) | 4 | 4 |
| T1pub repair | stage-13 roots, Orchard | 129 | 2432 / 3918 / 6203 | 2272 / 3503 / 5402 | 17 (0.13) | 4847 | 81 (0.63) | 48 | 8 |
| T1pub repair | stage-13 roots, drc | 234 | 2731 / 4112 / 6528 | 2542 / 3806 / 5314 | 32 (0.14) | 4847 | 145 (0.62) | 89 | 9 |
| T1pub repair | all | 591 | 3106 / 5215 / 8000 | 2756 / 4038 / 5854 | 149 (0.25) | 4847 | 280 (0.47) | 311 | 9 |
| T1pub improve | Stream 1 | 341 | 3377 / 4771 / 7068 | 2938 / 4168 / 5756 | 67 (0.20) | 5041 | 182 (0.53) | 159 | 9 |
| T1pub improve | stage-13 roots, Orchard | 314 | 1875 / 2880 / 4934 | 1804 / 2770 / 4603 | 16 (0.05) | 5041 | 238 (0.76) | 76 | 8 |
| T1pub improve | stage-13 roots, drc | 425 | 1678 / 2701 / 4116 | 1649 / 2654 / 3870 | 15 (0.04) | 5041 | 355 (0.84) | 70 | 9 |
| T1pub improve | all | 1080 | 2027 / 3427 / 5414 | 1930 / 3112 / 4714 | 98 (0.09) | 5041 | 775 (0.72) | 305 | 9 |
| T3 repair | Stream 1 | 135 | 8000 / 8000 / 8000 | 1451 / 3125 / 5153 | 102 (0.76) | 4084 | 19 (0.14) | 116 | 15 |
| T3 repair | all | 135 | 8000 / 8000 / 8000 | 1451 / 3125 / 5153 | 102 (0.76) | 4084 | 19 (0.14) | 116 | 15 |
| T3 improve | Stream 1 | 244 | 5489 / 8000 / 8000 | 3200 / 5187 / 6578 | 132 (0.54) | 5061 | 55 (0.23) | 189 | 20 |
| T3 improve | Stream 2 | 26 | 3851 / 8000 / 8000 | 2935 / 3542 / 4201 | 14 (0.54) | 5061 | 11 (0.42) | 15 | 7 |
| T3 improve | all | 270 | 5254 / 8000 / 8000 | 3088 / 4796 / 6512 | 146 (0.54) | 5061 | 66 (0.24) | 204 | 26 |
| cell | fcr1 update 18: closed replies | cap | kept | sgo1 + sgo1L update 1: closed first replies | cap | kept |
|---|---|---|---|---|---|---|
| T4 repair | 63 | 5162 | 59 | 77 | 6051 | 100 |
| T4 improve | 191 | 3448 | 332 | 158 | 4672 | 575 |
| T1pub repair | 665 | 4847 | 280 | 88 | 5180 | 293 |
| T1pub improve | 0 | not stored | - | 32 | 5041 | 775 |
| T3 repair | 98 | 4084 | 19 | 0 | not stored | - |
| T3 improve | 536 | 5061 | 66 | 0 | not stored | - |

The cap decides the kept count, and the two stored sources of fcr1g17's lengths give different caps:

| cell | fcr1 update 18: closed replies | cap | kept | sgo1 + sgo1L update 1: closed first replies | cap | kept |
|---|---|---|---|---|---|---|
| T4 repair | 63 | 5162 | 59 | 77 | 6051 | 100 |
| T4 improve | 191 | 3448 | 332 | 158 | 4672 | 575 |
| T1pub repair | 665 | 4847 | 280 | 88 | 5180 | 293 |
| T1pub improve | 0 | not stored | - | 32 | 5041 | 775 |
| T3 repair | 98 | 4084 | 19 | 0 | not stored | - |
| T3 improve | 536 | 5061 | 66 | 0 | not stored | - |

Roots with every chain turn (before the Gate 3 filter) kept: T1pub improve 97 of 201, T1pub repair 96 of 219, T4 repair 31 of 248, T4 improve 19 of 415,
T3 improve 2 of 18, T3 repair 0 of 38. If the chains of gaining non-winner branches are added, 3,769 of 9,751 turns are kept.

## 3. Call index of the start state

Call index = solver calls used in the source episode before the turn (0 = design0).

| cell of the turn | set | 0 | 1-4 | 5-10 | 11-20 | 21-40 | designs in the table q25 / q50 / q75 | max |
|---|---|---|---|---|---|---|---|---|
| T4 repair | Stream 1 | 23 | 50 | 0 | 0 | 0 | 1 / 1 / 2 | 3 |
| T4 repair | stage-13 roots, Orchard | 0 | 78 | 66 | 45 | 6 | 2 / 3 / 5 | 18 |
| T4 repair | stage-13 roots, drc | 0 | 33 | 26 | 20 | 5 | 2 / 3 / 6 | 18 |
| T4 repair | all | 23 | 161 | 92 | 65 | 11 | 2 / 2 / 4 | 18 |
| T4 improve | Stream 1 | 35 | 227 | 312 | 288 | 215 | 5 / 10 / 18 | 39 |
| T4 improve | Stream 2 | 0 | 1 | 7 | 0 | 0 | 5 / 6 / 7 | 8 |
| T4 improve | stage-13 roots, Orchard | 0 | 42 | 223 | 130 | 13 | 6 / 8 / 11 | 36 |
| T4 improve | stage-13 roots, drc | 0 | 63 | 301 | 145 | 9 | 6 / 8 / 11 | 36 |
| T4 improve | all | 35 | 333 | 843 | 563 | 237 | 5 / 9 / 13 | 39 |
| T1pub repair | Stream 1 | 18 | 64 | 66 | 48 | 21 | 3 / 7 / 13 | 36 |
| T1pub repair | Stream 2 | 0 | 0 | 2 | 9 | 0 | 12 / 14 / 18 | 20 |
| T1pub repair | stage-13 roots, Orchard | 0 | 0 | 14 | 64 | 51 | 14 / 19 / 28 | 38 |
| T1pub repair | stage-13 roots, drc | 0 | 6 | 36 | 128 | 64 | 13 / 16 / 21 | 38 |
| T1pub repair | all | 18 | 70 | 118 | 249 | 136 | 8 / 15 / 20 | 38 |
| T1pub improve | Stream 1 | 0 | 5 | 32 | 119 | 185 | 16 / 22 / 30 | 40 |
| T1pub improve | stage-13 roots, Orchard | 0 | 3 | 26 | 99 | 186 | 16 / 24 / 33 | 40 |
| T1pub improve | stage-13 roots, drc | 0 | 0 | 44 | 201 | 180 | 15 / 18 / 29 | 40 |
| T1pub improve | all | 0 | 8 | 102 | 419 | 551 | 15 / 22 / 30 | 40 |
| T3 repair | Stream 1 | 24 | 76 | 21 | 11 | 3 | 1 / 2 / 4 | 10 |
| T3 repair | all | 24 | 76 | 21 | 11 | 3 | 1 / 2 / 4 | 10 |
| T3 improve | Stream 1 | 4 | 42 | 85 | 73 | 40 | 6 / 10 / 15 | 39 |
| T3 improve | Stream 2 | 0 | 2 | 6 | 7 | 11 | 11 / 14 / 25 | 38 |
| T3 improve | all | 4 | 44 | 91 | 80 | 51 | 6 / 10 / 16 | 39 |

"Designs in the table" counts the designs the prompt already holds, design0 included. The prompt has no separate table: it is
the dialogue so far, and the last 3 readings are shown in full (`k_used` = 3 for all 4,439 turns).

Call index of the root's own start state, for roots that give at least one row:

| root start call | set | 0 | 1-4 | 5-10 | 11-20 | 21-40 |
|---|---|---|---|---|---|---|
| T4 repair | Stream 1 | 41 | 0 | 0 | 0 | 0 |
| T4 repair | stage-13 roots, Orchard | 0 | 70 | 45 | 34 | 1 |
| T4 repair | stage-13 roots, drc | 0 | 27 | 15 | 15 | 0 |
| T4 improve | Stream 1 | 46 | 0 | 0 | 0 | 0 |
| T4 improve | Stream 2 | 0 | 1 | 2 | 0 | 0 |
| T4 improve | stage-13 roots, Orchard | 0 | 37 | 92 | 31 | 5 |
| T4 improve | stage-13 roots, drc | 0 | 52 | 114 | 32 | 3 |
| T1pub repair | Stream 1 | 26 | 0 | 0 | 0 | 0 |
| T1pub repair | Stream 2 | 0 | 0 | 1 | 3 | 0 |
| T1pub repair | stage-13 roots, Orchard | 0 | 0 | 10 | 27 | 26 |
| T1pub repair | stage-13 roots, drc | 0 | 7 | 17 | 67 | 35 |
| T1pub improve | stage-13 roots, Orchard | 0 | 3 | 12 | 27 | 44 |
| T1pub improve | stage-13 roots, drc | 0 | 2 | 16 | 55 | 42 |
| T3 repair | Stream 1 | 38 | 0 | 0 | 0 | 0 |
| T3 improve | Stream 1 | 9 | 0 | 0 | 0 | 0 |
| T3 improve | Stream 2 | 1 | 0 | 3 | 2 | 3 |

## 4. Stored Flash-teacher training episodes

Chain turns here = ancestors of the first raw-feasible design or of any design that raised the raw incumbent. This is wider than
the new-class rule of item 1.

| family | set | source | problems | episodes | assistant turns | chain turns | of these in repair |
|---|---|---|---|---|---|---|---|
| T3 | rounds 1-2 | `TR/runs/harness/v4/teacher_T3/teacher_dsv41f` | 50 | 50 | 2,015 | 1,408 | 121 |
| T3 | round 3 | `D9/rows_r3/src/teacher_dsv41f` | 50 | 147 | 3,117 | 2,188 | 331 |
| T4 | rounds 1-2, first T4 revision | `TR/runs/harness/v4/teacher_T4/teacher_dsv41f` | 47 | 47 | 1,965 | 1,101 | 59 |
| T4 | round 3, first T4 revision | `D9/rows_r3/src/teacher_dsv41f` | 47 | 171 | 3,511 | 2,064 | 231 |
| T4 | the above replayed on the current T4 revision | `D9/s5_teacher_T4` | 47 | 206 | 4,991 | 2,878 | 281 |
| T1pub | continuation windows from 612 stored states, not whole episodes | `TR/flash_x2/run/C` | 9 | 1,224 windows | 7,355 | 1,536 (in 446 windows) | 563 |
| T2pub | - | not stored | - | - | - | - | - |

- Current problem sets: `R9/s15_inv/problems.json` (from pool_pkb1 and pool_exr1). The Flash T3 episodes cover 50 of the 158 T3
  problems, the T4 episodes 47 of 88. Three more T4 boards with 15 episodes (14 replayed) are outside the current pool.
- The replayed T4 set holds 206 of the 218 episodes in the two rows above it, on the current revision; do not add the three rows.
- T1pub: lab27 step 8's own rule kept 226 windows with 709 replies on the parent path and trained on 574 of them
  (`D9/lab27s8/in/flash/report.md`).
- cs3's T1 and T2 episodes are on the older T1 and T2 sets, not T1pub or T2pub: T1 187 episodes, 5,509 turns, 637 chain turns;
  T2 232 episodes, 5,522 turns, 3,519 chain turns (same two sources, 50 problems each).

## 5. Training files of cs3 and lab27 step 8

| run | rows | T1 (old) | T2 (old) | T1pub | T2pub | T3 | T4 | epochs | steps of 16 | lr | start |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cs3 round 1 | 2,937 | 750 | 750 | 0 | 0 | 687 | 750 | 1 | 184 | 1e-4 | base Qwen3.5-9B |
| cs3 round 2 | 6,236 | 1,559 | 1,559 | 0 | 0 | 1,559 | 1,559 | 1 | 390 | 1e-4 | round 1 |
| cs3 round 3 (= cs3) | 13,578 | 2,962 | 3,883 | 0 | 0 | 3,152 | 3,581 | 1 | 849 | 1e-4 | round 2 |
| lab27 step 8 | 11,416 | 1,301 | 0 | 3,392 | 246 | 3,152 | 3,325 | 1 | 714 | 1e-4 | cs3 |

All runs: LoRA r 64, alpha 32, cosine decay to 0, weight decay .01; 10 warm-up steps in rounds 2-3 and lab27 step 8. cs3 thus
had 1,423 steps in three passes from the base model.

lab27 step 8 by writer:

| family | rows | writer |
|---|---|---|
| T1 (old) | 1,301 | Flash |
| T1pub | 2,296 | Flash, 574 distinct rows x 4 |
| T1pub | 1,096 | 27B, 274 distinct rows x 4 |
| T2pub | 246 | 27B |
| T3 | 3,152 | Flash |
| T4 | 2,006 / 1,319 | Flash / 27B |

Sources: round 1 `D9/rows/rows_9b.jsonl.report.json`; round 2 `D9/LOG.txt` line 55 (rows, lr, warm-up, start), with its
per-family split and the step counts of rounds 1-2 from the project notes, because the round 1-2 run folders are no longer on
drc; round 3 `D9/rows_r3/rows_r3.report.json`, `D9/run3/config.resolved.json`, `D9/run3/metrics.jsonl`; lab27 step 8
`R9/lab27/step8/LOG.txt`, `R9/lab27/step8/lab27s8_train.sh`, `D9/lab27s8/cfg_s8.yaml`, `D9/lab27s8/rows/rows_s8.jsonl`.

## 6. Stored 9B training sessions, T3 and T2pub

Sessions with G+ > 0 and D = 0 in the stored session record (`R9/<run>/rollouts_*/step*/defer/*.json`). "No bad turn" = the
session's own turns hold no refused, malformed or diverged action and none ended at the think budget.

| run | cell | sessions | positive and D = 0 | and no bad turn | own turns in those | problems |
|---|---|---|---|---|---|---|
| fcr1 (18 updates) | T3 improve | 3,633 | 377 | 300 | 899 | 39 |
| fcr1 | T3 repair | 1,080 | 480 | 451 | 687 | 63 |
| cbr1 (8) | T3 improve | 1,622 | 289 | 246 | 568 | 38 |
| cbr1 | T3 repair | 462 | 193 | 188 | 306 | 32 |
| mfr1 (8) | T3 improve | 1,536 | 361 | 246 | 983 | 36 |
| mfr1 | T3 repair | 448 | 155 | 147 | 224 | 29 |
| all | T3 | 8,781 | 1,855 | 1,578 | 3,667 | |

Of these, written by fcr1g17's own weights (fcr1 update 18, cbr1 update 1, mfr1 update 1):

| cell | sessions | positive and D = 0 | and no bad turn | own turns in those |
|---|---|---|---|---|
| T3 improve | 576 | 88 | 78 | 238 |
| T3 repair | 168 | 50 | 48 | 84 |

- T2pub: **0 stored sessions** in fcr1 and every later run. mfr1's T2pub starts were used for the KL term only.
- T3: 0 sessions in sgo1, sgo1L, gpk1, gpk1c2 and gpk1g; those runs hold T4 and T1pub only. cbd1e was supervised and has none.
- The last T2pub sessions are in exr1, the stage before fcr1: 3,160 sessions, 1,257 positive with D = 0, 50 problems. Its record
  does not store the number of own turns for T2pub, so the bad-turn share is not counted.
- The other sessions in the first table were written by weights before or after fcr1g17.

## Scripts and outputs

Scripts in `analysis/small_base_scout/rl9b_orchard/rl_newsets/rs1k/up_p8/orchard/gpk1_prep/readouts/`: `s15_inv_trees.py`,
`s15_lcap.py`, `s15_inv_agg.py` (items 1-3), `s15_inv_teacher.py` (item 4), `s15_inv_9b.py` (item 6). Outputs: `R9/s15_inv/`
(`trees_orchard.json`, `trees_drc.json`, `agg.md`, `lcap_cells.json`, `lcap_sgo1.json`, `ninb.json`), drc `/storage/wxu/s15_inv/`
(`trees_drc.json`, `teacher_drc.json`), `TR/s15_inv/teacher_trace.json`.

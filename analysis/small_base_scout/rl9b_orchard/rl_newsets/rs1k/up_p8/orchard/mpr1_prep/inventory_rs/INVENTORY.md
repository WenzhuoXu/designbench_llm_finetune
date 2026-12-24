# Reverse-start entries of the stored chains, no think cap, no natural-close filter

5074 logs, 18466 chain starts, 9303 distinct (state, k) entries on 8491 states.

| cell | source | k 1 | k 2 | k 3 | k 4 | k 5 | k 6 | k 7-10 | k 11+ | entries | states | problems | state in capped pool | same (state, k) in capped pool | every turn inside the cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T4 improve | 27B | 2504 | 779 | 353 | 178 | 61 | 23 | 12 | 0 | 3910 | 3564 | 88 | 1562 | 1144 | 955 |
| T4 improve | Flash | 709 | 224 | 132 | 88 | 60 | 43 | 98 | 48 | 1402 | 1351 | 47 | 800 | 787 | 1175 |
| T4 improve | 27B+Flash | 2 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 5 | 5 | 5 | 5 | 5 | 4 |
| T4 improve | all | 3215 | 1005 | 485 | 267 | 121 | 66 | 110 | 48 | 5317 | 4910 | 88 | 2367 | 1936 | 2134 |
| T4 repair | 27B | 518 | 227 | 96 | 29 | 0 | 0 | 0 | 0 | 870 | 780 | 41 | 457 | 343 | 208 |
| T4 repair | Flash | 137 | 46 | 14 | 3 | 1 | 0 | 0 | 0 | 201 | 179 | 35 | 189 | 175 | 178 |
| T4 repair | 27B+Flash | 3 | 12 | 1 | 0 | 0 | 0 | 0 | 0 | 16 | 13 | 13 | 16 | 14 | 14 |
| T4 repair | all | 658 | 285 | 111 | 32 | 1 | 0 | 0 | 0 | 1087 | 946 | 41 | 662 | 532 | 400 |
| T1pub repair | 27B | 457 | 255 | 146 | 89 | 56 | 34 | 70 | 121 | 1228 | 1044 | 9 | 609 | 559 | 536 |
| T1pub repair | Flash | 195 | 120 | 101 | 64 | 49 | 19 | 0 | 0 | 548 | 535 | 7 | 366 | 362 | 362 |
| T1pub repair | all | 652 | 375 | 247 | 153 | 105 | 53 | 70 | 121 | 1776 | 1579 | 9 | 975 | 921 | 898 |
| T1pub improve | 27B | 519 | 142 | 95 | 61 | 35 | 23 | 4 | 0 | 879 | 817 | 9 | 526 | 288 | 598 |
| T1pub improve | Flash | 162 | 52 | 15 | 9 | 5 | 1 | 0 | 0 | 244 | 239 | 7 | 46 | 46 | 208 |
| T1pub improve | all | 681 | 194 | 110 | 70 | 40 | 24 | 4 | 0 | 1123 | 1056 | 9 | 572 | 334 | 806 |

Problems per k:

| cell | k 1 | k 2 | k 3 | k 4 | k 5 | k 6 | k 7-10 | k 11+ |
|---|---|---|---|---|---|---|---|---|
| T4 improve | 88 | 88 | 84 | 71 | 56 | 41 | 44 | 12 |
| T4 repair | 41 | 40 | 35 | 18 | 1 | 0 | 0 | 0 |
| T1pub repair | 9 | 9 | 9 | 9 | 9 | 8 | 8 | 8 |
| T1pub improve | 9 | 8 | 8 | 8 | 7 | 6 | 4 | 0 |

Same (state, k) in the capped pool, per k:

| cell | k 1 | k 2 | k 3 | k 4 | k 5 | k 6 | k 7-10 | k 11+ |
|---|---|---|---|---|---|---|---|---|
| T4 improve | 1573 | 227 | 91 | 45 | 0 | 0 | 0 | 0 |
| T4 repair | 437 | 78 | 15 | 2 | 0 | 0 | 0 | 0 |
| T1pub repair | 512 | 215 | 108 | 48 | 32 | 6 | 0 | 0 |
| T1pub improve | 254 | 41 | 21 | 18 | 0 | 0 | 0 | 0 |

Entries per source set (an entry in two sets counts in both):

| cell | drc_s1 | drc_s13 | flash_t1c | flash_t4 | s1 | s13 | s2 |
|---|---|---|---|---|---|---|---|
| T4 improve | 217 | 1155 | 0 | 1407 | 1646 | 888 | 9 |
| T4 repair | 27 | 214 | 0 | 217 | 159 | 486 | 0 |
| T1pub repair | 118 | 570 | 548 | 0 | 238 | 287 | 15 |
| T1pub improve | 159 | 399 | 244 | 0 | 66 | 255 | 0 |

Median bar per k (trained units):

| cell | k 1 | k 2 | k 3 | k 4 | k 5 | k 6 | k 7-10 | k 11+ |
|---|---|---|---|---|---|---|---|---|
| T4 improve | 0.262 | 0.270 | 0.216 | 0.169 | 0.126 | 0.132 | 0.208 | 0.266 |
| T4 repair | 0.465 | 0.456 | 0.456 | 0.443 | 0.465 | - | - | - |
| T1pub repair | 0.369 | 0.367 | 0.367 | 0.369 | 0.360 | 0.377 | 0.421 | 0.383 |
| T1pub improve | 0.141 | 0.187 | 0.218 | 0.374 | 0.362 | 0.333 | 0.087 | - |

Chain starts that gave no entry:

- T1pub|improve | first action outside the gate: 3098
- T1pub|improve | no paying turn: 142
- T1pub|improve | no paying turn, a finished value not cached: 118
- T1pub|improve | start value not cached: 568
- T4|improve | D < 0 at the paying turn: 99
- T4|improve | no paying turn: 2090
- T4|improve | no paying turn, a finish not cached: 744
- T4|improve | start value not cached: 339

Chain starts through a Flash turn whose reply was written on a state that differs on the current T4 solver (kept: the entry uses the re-solved state): {'T4|improve': 439, 'T4|repair': 3}

Chain starts through a turn the harness marked not accepted (kept: the turn was played): {'T4|repair': 3}

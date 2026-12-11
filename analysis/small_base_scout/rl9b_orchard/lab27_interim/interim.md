# lab27 interim score, snapshot 2026-12-11 14:20:04
Interim count on a non-random subset: the states complete at the snapshot, selected by the claim order (below). U is computed with the old T3/T4 references; lab27 rows are re-scored once those references are rebuilt.

## states complete / total
- family: T3 112/400; T4 115/400
- kind: fresh 217/777; hzn1 10/23
- calls left: 06-10 39/117; 11-20 82/306; 21-30 69/242; 31-39 37/135
- family x calls left: T3 06-10 19/57; T3 11-20 43/151; T3 21-30 32/125; T3 31-39 18/67; T4 06-10 20/60; T4 11-20 39/155; T4 21-30 37/117; T4 31-39 19/68
- stratum: T3|improve|c0 18/67; T3|improve|c1 32/125; T3|improve|c2 43/151; T3|improve|c3 19/57; T4|improve|c0 19/68; T4|improve|c1 37/117; T4|improve|c2 39/155; T4|improve|c3 20/60
- all: 227/800

## wins and margins (win: a 27B continuation's U above every cs3 sibling's U; margin = best 27B U - best cs3 U)
- all: states 227, wins 131 (0.577), ties 14 (no continuation gained: 1), cs3 any gain 0.974, 27B any gain 0.978
  margin over all complete states: q25 -0.0102  median +0.0018  q75 +0.0347  (n 227; min -0.7662, max +3.2427)
  margin over wins: q25 +0.0063  median +0.0220  q75 +0.1196  (n 131; min +0.0000, max +3.2427)
- T3: states 112, wins 76 (0.679), ties 0 (no continuation gained: 0), cs3 any gain 1.000, 27B any gain 0.991
  margin over all complete states: q25 -0.0023  median +0.0023  q75 +0.0099  (n 112; min -0.0660, max +0.0967)
  margin over wins: q25 +0.0022  median +0.0068  q75 +0.0146  (n 76; min +0.0000, max +0.0967)
  calls left 06-10: states 19, wins 12 (0.632), median margin +0.0015
  calls left 11-20: states 43, wins 28 (0.651), median margin +0.0018
  calls left 21-30: states 32, wins 24 (0.750), median margin +0.0082
  calls left 31-39: states 18, wins 12 (0.667), median margin +0.0073
- T4: states 115, wins 55 (0.478), ties 14 (no continuation gained: 1), cs3 any gain 0.948, 27B any gain 0.965
  margin over all complete states: q25 -0.0802  median +0.0000  q75 +0.1472  (n 115; min -0.7662, max +3.2427)
  margin over wins: q25 +0.0794  median +0.1544  q75 +0.4468  (n 55; min +0.0080, max +3.2427)
  calls left 06-10: states 20, wins 13 (0.650), median margin +0.0365
  calls left 11-20: states 39, wins 15 (0.385), median margin +0.0000
  calls left 21-30: states 37, wins 17 (0.459), median margin -0.0003
  calls left 31-39: states 19, wins 10 (0.526), median margin +0.0080

## how the complete states were selected
States are claimed in the order of their 'order' field. drc runs g27 only, ascending from order 0; Orchard (run/ORDER_REVERSE) runs g27 and cs3 descending from the last order; cs3 runs only on Orchard; hzn1 states take their three cs3 siblings from stored paths and need only the two 27B units.
| order decile | states | complete | g27 units done | cs3 units done | hzn1 states | T3 states | T3 complete |
|---|---|---|---|---|---|---|---|
| 0-79 | 80 | 2 | 160 | 0 | 2 | 40 | 2 |
| 80-159 | 80 | 1 | 160 | 0 | 1 | 40 | 0 |
| 160-239 | 80 | 0 | 13 | 33 | 2 | 40 | 0 |
| 240-319 | 80 | 0 | 0 | 221 | 1 | 40 | 0 |
| 320-399 | 80 | 0 | 0 | 231 | 3 | 40 | 0 |
| 400-479 | 80 | 0 | 0 | 228 | 4 | 40 | 0 |
| 480-559 | 80 | 0 | 0 | 231 | 3 | 40 | 0 |
| 560-639 | 80 | 64 | 141 | 237 | 1 | 40 | 30 |
| 640-719 | 80 | 80 | 160 | 228 | 4 | 40 | 40 |
| 720-799 | 80 | 80 | 160 | 234 | 2 | 40 | 40 |
- 27B source of the complete states: drc 3, orchard 224
- order of the complete states: min 12, median 686, max 799

## pace (done markers in lab27/run/done; drc markers arrive through the 30-min sync)
- drc g27: 18.0 units/h over the last 2 h
- orchard cs3: 456.0 units/h over the last 2 h
- orchard g27: 130.5 units/h over the last 2 h
- drc window ends at its last synced marker 14:06; Orchard window ends at the snapshot
- done markers 2437 (final fails 0); left g27 806, cs3 688
- g27: 148.5 units/h -> left in 5.4 h, end 12-11 19:45
- cs3: 456.0 units/h -> left in 1.5 h, end 12-11 15:50
- all units: 604.5 units/h -> 1494 left in 2.5 h, end 12-11 16:48

# Feasible T1pub designs in the lineage's stored training episodes (12-29, scan_t1pub.py; stored readings, not yet solved on the t1op stack)

Distinct designs proposed by the trained model, by the run that first holds them. "path" = rs1k, rs1k2, rs1k3, imp1, pkb1, fcr1; "stage 17" = tlc17, tlc17b;
"other runs from the head" = txr1, cbr1, mfr1, sgo1, sgo1L, gpk1, gpk1c2, gpk1g, mpr1 (weights not kept). Designs of other models in the pools
(Flash, 27B, SFT and collection policies) are not counted.

| circuit | path | stage 17 | other runs from the head | all |
|---|---|---|---|---|
| Alfio_RAFFC | 678 | 114 | 2376 | 3168 |
| HoiLee_AFFC | 674 | 167 | 2368 | 3209 |
| Leung_DFCFC1 | 637 | 112 | 2032 | 2781 |
| Leung_DFCFC2 | 1068 | 364 | 2793 | 4225 |
| Leung_NMCF | 1266 | 327 | 3153 | 4746 |
| Leung_NMCNR | 260 | 111 | 1472 | 1843 |
| Qu2017_AZC | 18 | 1 | 415 | 434 |
| Ramos_PFC | 968 | 263 | 2077 | 3308 |
| Yan_AZ | 25 | 9 | 386 | 420 |

One stored single-verb edit applied to a feasible parent gave an infeasible design in 41 to 71 % of cases, by circuit (edits_stat.py).
Stage 17b, design-0 T1pub chains ended in 113 updates of 48 slots: 438.

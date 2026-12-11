# What the public analog and truss benchmarks ship: inventory, 2026-12-11

Read-only inventory for rebuilding problem definitions with verified references. Sources are the releases' own
files and papers, read on trace (files on trace, no Orchard). No solver was run for this note: the re-solve figures
in 1.6 come from records already filled on trace. "Not found" means the item was searched for in the files named
and is absent. No recommendation is made.

Paths used below:

- `LB` = `/trace/scratch/biosimmlab/wxu2/dopt/data/loadbench_tb` (the release's example runs, as ingested in W1)
- `LBR` = `/trace/scratch/biosimmlab/wxu2/dopt/inv/lb_release/<zip>/<topology>/` (files read from Zenodo 21759759 by
  HTTP byte range for this note: FinalPOF*, param_match.txt, struct_recognition.xml, partitioning.xml and the head of
  all_sims.csv)
- `INV` = `/trace/scratch/biosimmlab/wxu2/dopt/inv` (scripts and outputs of this note)
- `AG` = `/trace/home/wxu2/dopt/data/src/AnalogGym` (git commit 0a9d1390, 2025-10-29)
- `T3` = `dopt/families/t3_frame` in worktree `wonderful-heisenberg-ccea67`

---

## 1. LOADBench (Zenodo 21759759; paper arXiv 2610.21591v2, MLCAD'26, read in full)

### 1.1 Topologies per stage family

| Family (release zip) | Topologies in the release | With a non-empty FinalPOFfull.csv | Used in W1 records |
|---|---|---|---|
| OneStageOpAmps | 31 | 30 | 30 |
| TwoStageOpAmps | 44 | 38 (2 of them with 3 and 2 points) | 36 |
| ThreeStageOpAmps | 18 | 11 | 11 |
| SymmetricalOpAmps | 8 | 8 | 8 |
| Total | 101 | 87 | 85 |

- Counts of 101 = 31 + 44 + 18 + 8: Zenodo record description (`INV/zenodo_21759759.json`); the four zips' central
  directories list the same topology folders (`INV/lb_zipdir.py`, `INV/lb_release/`).
- `AllCombinedTestbenches.zip` holds 101 .cir files (`LB/AllCombinedTestbenches/`).
  `TopologySelectionAndInverseSizingBenchmark.zip` repeats 15 of the topologies (`INV/tsis_list.txt`).
- Per topology the release ships `example_run/` (CombinedTestBench.cir, params.cir, .spiceinit,
  standalone_tb_extract.py), `param_match.txt`, `FinalPOFfull.csv`, `FinalPOFtrain.csv`, `FinalPOFtest.csv`,
  `all_sims.zip` (one CSV, 150-500 MB compressed), `partitioning.xml` and `struct_recognition.xml`.
- Not found in the release: `constraint_settings.xml` (referenced by standalone_tb_extract.py line 31 as the source
  of its CONSTRAINTS list) and any NSGA-II configuration file.

### 1.2 Designs per topology in the archive, and how many satisfy the sizing rules

- Full archive: the paper's search budget is population 1024 x 1000 generations, about 10^6 simulations per
  circuit (Sec. 2.3, Sec. 3.4); the all_sims files hold 2048 rows per generation in all 101 topologies. Row counts and
  sizing-rule counts over the complete all_sims files: not measured. The 101 files are 33.8 GB compressed (OneStage
  8.2, TwoStage 15.0, ThreeStage 7.3, Symmetrical 3.3 GB); reading them in full needs the owner's yes under the
  5 GB rule.
- Pareto fronts (`FinalPOFfull.csv`): 87 of 101 topologies have one. OneStage 30 fronts of 1010-1024 points
  (30,607 in all); TwoStage 38, of which 36 have 989-1024 points (36,762) and 2 have 3 and 2 points
  (SimpleOpAmp11_7, SimpleOpAmp35_7); ThreeStage 11, 1009-1024 points (11,200); Symmetrical 8, 1014-1024 points
  (8,176). No front: SimpleOpAmp116; TwoStage SimpleOpAmp114_7, 11_8, 13_7, 34_7, 34_8, 8_8; ThreeStage
  SimpleOpAmp1_1_7, 1_1_8, 47_1_1, 47_1_10, 47_1_2, 47_2_pfc2, 54_1_1. The front files carry no sizing-rule
  column; of the 487 Pareto points used as W1 witnesses, all 487 meet the sizing rules on our backend (1.6).
- Measured on the heads of all_sims (the first 7-20 complete generations per topology, 2,394,112 rows;
  `INV/lb_rules_head.py`, `INV/lb_rules_head.json`). A rule column counts as met when its value is finite and >= 0;
  under this reading every row the archive marks feasible meets every rule (0 exceptions in 201,996 rows).

| Family | Topologies | Head rows | All sizing rules met | Archive feasible (rules and Table 2) | Topologies with a rules-met row | Topologies with a feasible row | Generation 0: rules met |
|---|---|---|---|---|---|---|---|
| OneStage | 31 | 892,928 | 260,616 | 172,782 | 31 | 22 | 7,958 of 63,488 |
| TwoStage | 44 | 1,013,760 | 71,442 | 29,214 | 43 | 5 | 3,037 of 90,112 |
| ThreeStage | 18 | 323,584 | 751 | 0 | 13 | 0 | 16 of 36,864 |
| Symmetrical | 8 | 163,840 | 2,762 | 0 | 8 | 0 | 162 of 16,384 |
| Total | 101 | 2,394,112 | 335,571 | 201,996 | 95 | 27 | 11,173 of 206,848 |

Per topology (`INV/lb_table.md`; free parameters are the `param_*` columns of all_sims, linked parameters those
`param_match.txt` ties to another device):

| Family | Topology | FinalPOFfull rows (train + test) | Free params (W / L / M / C) | Linked params | all_sims.zip MB | Head: complete gens | Head rows | Rules met | Archive feasible | In W1 |
|---|---|---|---|---|---|---|---|---|---|---|
| OneStage | SimpleOpAmp1 | 1015 (913 + 102) | 11 (4 / 3 / 4 / 0) | 7 | 249 | 17 | 34816 | 13248 | 11746 | yes |
| OneStage | SimpleOpAmp115 | 1024 (921 + 103) | 34 (13 / 8 / 13 / 0) | 11 | 407 | 11 | 22528 | 17 | 0 | yes |
| OneStage | SimpleOpAmp116 | none | 32 (11 / 8 / 13 / 0) | 13 | 303 | 11 | 22528 | 2 | 0 | no |
| OneStage | SimpleOpAmp119 | 1024 (921 + 103) | 32 (12 / 8 / 12 / 0) | 16 | 250 | 11 | 22528 | 13128 | 11818 | yes |
| OneStage | SimpleOpAmp12 | 1024 (921 + 103) | 19 (7 / 5 / 7 / 0) | 11 | 260 | 13 | 26624 | 239 | 6 | yes |
| OneStage | SimpleOpAmp13 | 1016 (914 + 102) | 13 (4 / 4 / 5 / 0) | 12 | 235 | 18 | 36864 | 12173 | 7998 | yes |
| OneStage | SimpleOpAmp130 | 1021 (918 + 103) | 28 (11 / 6 / 11 / 0) | 16 | 341 | 12 | 24576 | 824 | 0 | yes |
| OneStage | SimpleOpAmp2 | 1011 (909 + 102) | 16 (6 / 4 / 6 / 0) | 5 | 263 | 16 | 32768 | 6823 | 1532 | yes |
| OneStage | SimpleOpAmp30 | 1010 (909 + 101) | 14 (4 / 4 / 6 / 0) | 10 | 229 | 19 | 38912 | 488 | 18 | yes |
| OneStage | SimpleOpAmp31 | 1024 (921 + 103) | 21 (8 / 5 / 8 / 0) | 6 | 313 | 16 | 32768 | 23898 | 17484 | yes |
| OneStage | SimpleOpAmp32 | 1024 (921 + 103) | 19 (6 / 5 / 8 / 0) | 8 | 169 | 17 | 34816 | 19154 | 13401 | yes |
| OneStage | SimpleOpAmp33 | 1024 (919 + 103) | 26 (10 / 6 / 10 / 0) | 7 | 240 | 12 | 24576 | 16312 | 12895 | yes |
| OneStage | SimpleOpAmp34 | 1024 (921 + 103) | 24 (8 / 6 / 10 / 0) | 9 | 125 | 13 | 26624 | 5 | 0 | yes |
| OneStage | SimpleOpAmp36 | 1019 (917 + 102) | 17 (5 / 5 / 7 / 0) | 13 | 223 | 20 | 40960 | 11854 | 2449 | yes |
| OneStage | SimpleOpAmp4 | 1015 (913 + 102) | 14 (5 / 4 / 5 / 0) | 10 | 242 | 17 | 34816 | 19704 | 10989 | yes |
| OneStage | SimpleOpAmp40 | 1016 (914 + 102) | 16 (4 / 5 / 7 / 0) | 15 | 217 | 20 | 40960 | 6193 | 227 | yes |
| OneStage | SimpleOpAmp44 | 1022 (919 + 103) | 30 (12 / 6 / 12 / 0) | 13 | 347 | 12 | 24576 | 2055 | 0 | yes |
| OneStage | SimpleOpAmp46 | 1021 (918 + 103) | 26 (10 / 6 / 10 / 0) | 21 | 296 | 15 | 30720 | 5282 | 28 | yes |
| OneStage | SimpleOpAmp5 | 1019 (917 + 102) | 19 (7 / 5 / 7 / 0) | 11 | 107 | 13 | 26624 | 15 | 4 | yes |
| OneStage | SimpleOpAmp53 | 1024 (921 + 103) | 26 (10 / 6 / 10 / 0) | 21 | 158 | 13 | 26624 | 743 | 0 | yes |
| OneStage | SimpleOpAmp55 | 1024 (921 + 103) | 25 (9 / 6 / 10 / 0) | 23 | 308 | 13 | 26624 | 19603 | 16334 | yes |
| OneStage | SimpleOpAmp6 | 1011 (909 + 102) | 13 (4 / 4 / 5 / 0) | 12 | 235 | 18 | 36864 | 16182 | 9238 | yes |
| OneStage | SimpleOpAmp74 | 1021 (918 + 103) | 33 (12 / 7 / 14 / 0) | 16 | 342 | 12 | 24576 | 32 | 0 | yes |
| OneStage | SimpleOpAmp75 | 1024 (921 + 103) | 38 (15 / 8 / 15 / 0) | 14 | 406 | 10 | 20480 | 23 | 0 | yes |
| OneStage | SimpleOpAmp76 | 1024 (921 + 103) | 38 (14 / 8 / 16 / 0) | 17 | 311 | 10 | 20480 | 7549 | 5685 | yes |
| OneStage | SimpleOpAmp77 | 1024 (921 + 103) | 31 (12 / 7 / 12 / 0) | 22 | 203 | 12 | 24576 | 14674 | 11256 | yes |
| OneStage | SimpleOpAmp8 | 1013 (911 + 102) | 11 (4 / 3 / 4 / 0) | 7 | 248 | 17 | 34816 | 14688 | 11475 | yes |
| OneStage | SimpleOpAmp82 | 1017 (915 + 102) | 28 (9 / 7 / 12 / 0) | 26 | 311 | 13 | 26624 | 219 | 0 | yes |
| OneStage | SimpleOpAmp85 | 1024 (921 + 103) | 24 (9 / 6 / 9 / 0) | 12 | 342 | 12 | 24576 | 5858 | 971 | yes |
| OneStage | SimpleOpAmp93 | 1024 (921 + 103) | 29 (11 / 7 / 11 / 0) | 10 | 189 | 11 | 22528 | 14011 | 12530 | yes |
| OneStage | SimpleOpAmp95 | 1024 (921 + 103) | 27 (10 / 7 / 10 / 0) | 15 | 326 | 12 | 24576 | 15620 | 14698 | yes |
| Symmetrical | SymmetricalOpAmp12 | 1014 (912 + 102) | 23 (8 / 5 / 10 / 0) | 13 | 328 | 12 | 24576 | 1046 | 0 | yes |
| Symmetrical | SymmetricalOpAmp13 | 1023 (920 + 103) | 34 (13 / 8 / 13 / 0) | 11 | 418 | 10 | 20480 | 115 | 0 | yes |
| Symmetrical | SymmetricalOpAmp16 | 1024 (921 + 103) | 33 (13 / 7 / 13 / 0) | 12 | 424 | 10 | 20480 | 976 | 0 | yes |
| Symmetrical | SymmetricalOpAmp2 | 1023 (920 + 103) | 31 (12 / 7 / 12 / 0) | 11 | 401 | 10 | 20480 | 90 | 0 | yes |
| Symmetrical | SymmetricalOpAmp24 | 1023 (920 + 103) | 36 (14 / 8 / 14 / 0) | 12 | 424 | 10 | 20480 | 230 | 0 | yes |
| Symmetrical | SymmetricalOpAmp3 | 1023 (920 + 103) | 33 (13 / 7 / 13 / 0) | 12 | 416 | 10 | 20480 | 257 | 0 | yes |
| Symmetrical | SymmetricalOpAmp7 | 1023 (920 + 103) | 44 (17 / 10 / 17 / 0) | 13 | 499 | 8 | 16384 | 24 | 0 | yes |
| Symmetrical | SymmetricalOpAmp8 | 1023 (920 + 103) | 36 (14 / 8 / 14 / 0) | 12 | 402 | 10 | 20480 | 24 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp1_1_10 | 1021 (918 + 103) | 41 (15 / 9 / 15 / 2) | 12 | 420 | 9 | 18432 | 83 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp1_1_3 | 1021 (918 + 103) | 41 (15 / 9 / 15 / 2) | 12 | 429 | 9 | 18432 | 11 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp1_1_4 | 1020 (918 + 102) | 49 (18 / 11 / 18 / 2) | 13 | 432 | 8 | 16384 | 44 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp1_1_5 | 1017 (915 + 102) | 41 (14 / 9 / 16 / 2) | 15 | 351 | 9 | 18432 | 87 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp1_1_6 | 1024 (921 + 103) | 49 (17 / 11 / 19 / 2) | 16 | 459 | 8 | 16384 | 55 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp1_1_7 | none | 33 (12 / 7 / 12 / 2) | 11 | 278 | 11 | 22528 | 134 | 0 | no |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp1_1_8 | none | 41 (15 / 9 / 15 / 2) | 12 | 355 | 9 | 18432 | 26 | 0 | no |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp1_1_9 | 1017 (915 + 102) | 41 (14 / 9 / 16 / 2) | 15 | 374 | 9 | 18432 | 153 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp1_2_1 | 1009 (908 + 101) | 28 (10 / 6 / 10 / 2) | 10 | 348 | 13 | 26624 | 38 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp47_1_1 | none | 48 (18 / 10 / 18 / 2) | 25 | 403 | 8 | 16384 | 0 | 0 | no |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp47_1_10 | none | 54 (20 / 12 / 20 / 2) | 24 | 498 | 7 | 14336 | 3 | 0 | no |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp47_1_2 | none | 54 (20 / 12 / 20 / 2) | 24 | 402 | 7 | 14336 | 0 | 0 | no |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp47_2_1 | 1013 (911 + 102) | 48 (18 / 10 / 18 / 2) | 25 | 437 | 8 | 16384 | 0 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp47_2_pfc1 | 1020 (918 + 102) | 48 (18 / 10 / 18 / 2) | 25 | 447 | 8 | 16384 | 11 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp47_2_pfc2 | none | 49 (18 / 11 / 18 / 2) | 24 | 419 | 8 | 16384 | 6 | 0 | no |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp54_1_1 | none | 51 (19 / 11 / 19 / 2) | 24 | 434 | 8 | 16384 | 0 | 0 | no |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp54_2_1 | 1024 (921 + 103) | 51 (19 / 11 / 19 / 2) | 24 | 500 | 7 | 14336 | 0 | 0 | yes |
| ThreeStage | SimpleThreeStageOpAmp_SimpleOpAmp8_1_7 | 1014 (912 + 102) | 28 (10 / 6 / 10 / 2) | 10 | 348 | 12 | 24576 | 100 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp10_10 | 1022 (919 + 103) | 30 (11 / 7 / 11 / 1) | 7 | 337 | 12 | 24576 | 760 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp10_8 | 1023 (920 + 103) | 40 (15 / 9 / 15 / 1) | 9 | 433 | 9 | 18432 | 74 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp114_7 | none | 38 (13 / 9 / 15 / 1) | 17 | 317 | 10 | 20480 | 0 | 0 | no |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp11_7 | 3 (2 + 1) | 20 (7 / 5 / 7 / 1) | 11 | 139 | 16 | 32768 | 2091 | 0 | no |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp11_8 | none | 33 (12 / 8 / 12 / 1) | 13 | 254 | 12 | 24576 | 383 | 0 | no |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp12_10 | 1021 (918 + 103) | 28 (10 / 7 / 10 / 1) | 12 | 336 | 12 | 24576 | 1375 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp12_9 | 1023 (920 + 103) | 38 (13 / 9 / 15 / 1) | 17 | 451 | 10 | 20480 | 217 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp13_7 | none | 19 (6 / 5 / 7 / 1) | 13 | 143 | 16 | 32768 | 1427 | 0 | no |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp1_1 | 1024 (921 + 103) | 17 (6 / 4 / 6 / 1) | 8 | 279 | 15 | 30720 | 2836 | 54 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp1_5 | 1024 (921 + 103) | 30 (10 / 7 / 12 / 1) | 13 | 349 | 11 | 22528 | 8440 | 4771 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp29_7 | 1013 (911 + 102) | 30 (11 / 7 / 11 / 1) | 10 | 362 | 11 | 22528 | 638 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp30_8 | 1017 (915 + 102) | 35 (12 / 8 / 14 / 1) | 14 | 327 | 11 | 22528 | 51 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp31_9 | 1024 (921 + 103) | 40 (14 / 9 / 16 / 1) | 12 | 430 | 9 | 18432 | 10989 | 9582 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp33_7 | 1022 (919 + 103) | 40 (15 / 9 / 15 / 1) | 9 | 438 | 9 | 18432 | 19 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp34_7 | none | 40 (14 / 9 / 16 / 1) | 12 | 77 | 10 | 20480 | 6 | 0 | no |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp34_8 | none | 45 (16 / 10 / 18 / 1) | 13 | 377 | 9 | 18432 | 6 | 0 | no |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp35_7 | 2 (1 + 1) | 33 (12 / 8 / 12 / 1) | 13 | 236 | 11 | 22528 | 63 | 0 | no |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp39_7 | 1024 (917 + 103) | 32 (11 / 8 / 12 / 1) | 15 | 366 | 11 | 22528 | 52 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp39_9 | 1023 (920 + 103) | 37 (12 / 9 / 15 / 1) | 19 | 401 | 11 | 22528 | 257 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp3_2 | 1021 (918 + 103) | 30 (11 / 7 / 11 / 1) | 7 | 365 | 12 | 24576 | 111 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp3_6 | 1022 (919 + 103) | 43 (15 / 10 / 17 / 1) | 12 | 451 | 9 | 18432 | 50 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp43_10 | 1024 (921 + 103) | 40 (15 / 9 / 15 / 1) | 19 | 456 | 10 | 20480 | 103 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp43_5 | 1023 (920 + 103) | 37 (13 / 8 / 15 / 1) | 23 | 59 | 10 | 20480 | 622 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp43_9 | 1023 (920 + 103) | 37 (13 / 8 / 15 / 1) | 23 | 365 | 12 | 24576 | 4775 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp44_7 | 1024 (921 + 103) | 40 (15 / 9 / 15 / 1) | 13 | 437 | 10 | 20480 | 16 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp46_5 | 1019 (917 + 102) | 40 (14 / 9 / 16 / 1) | 26 | 401 | 11 | 22528 | 1251 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp46_9 | 1024 (921 + 103) | 40 (14 / 9 / 16 / 1) | 26 | 70 | 12 | 24576 | 18213 | 14799 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp47_1 | 1023 (920 + 103) | 37 (14 / 8 / 14 / 1) | 23 | 437 | 10 | 20480 | 56 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp47_9 | 1024 (921 + 103) | 45 (16 / 10 / 18 / 1) | 27 | 493 | 9 | 18432 | 126 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp4_1 | 1015 (913 + 102) | 20 (7 / 5 / 7 / 1) | 11 | 268 | 16 | 32768 | 1444 | 8 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp4_5 | 1020 (918 + 102) | 33 (11 / 8 / 13 / 1) | 16 | 382 | 11 | 22528 | 145 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp50_3 | 1024 (921 + 103) | 31 (12 / 6 / 12 / 1) | 20 | 335 | 13 | 26624 | 2905 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp51_3 | 1024 (921 + 103) | 38 (15 / 7 / 15 / 1) | 15 | 351 | 11 | 22528 | 66 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp55_5 | 1021 (918 + 103) | 39 (13 / 9 / 16 / 1) | 28 | 363 | 12 | 24576 | 612 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp5_2 | 1024 (921 + 103) | 28 (10 / 7 / 10 / 1) | 12 | 367 | 12 | 24576 | 104 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp71_5 | 1024 (921 + 103) | 42 (15 / 9 / 17 / 1) | 24 | 385 | 11 | 22528 | 1025 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp71_7 | 1023 (920 + 103) | 37 (14 / 8 / 14 / 1) | 20 | 394 | 10 | 20480 | 69 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp72_1 | 1020 (918 + 102) | 35 (12 / 8 / 14 / 1) | 21 | 400 | 11 | 22528 | 29 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp73_3 | 1024 (921 + 103) | 43 (17 / 8 / 17 / 1) | 16 | 378 | 11 | 22528 | 51 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp77_7 | 1022 (919 + 103) | 40 (15 / 9 / 15 / 1) | 23 | 418 | 10 | 20480 | 74 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp81_5 | 1023 (920 + 103) | 44 (15 / 10 / 18 / 1) | 29 | 386 | 11 | 22528 | 797 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp8_7 | 989 (890 + 99) | 17 (6 / 4 / 6 / 1) | 8 | 248 | 15 | 30720 | 6876 | 0 | yes |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp8_8 | none | 30 (11 / 7 / 11 / 1) | 10 | 273 | 11 | 22528 | 2001 | 0 | no |
| TwoStage | SimpleTwoStageOpAmp_SimpleOpAmp92_9 | 1022 (919 + 103) | 38 (13 / 9 / 15 / 1) | 17 | 427 | 10 | 20480 | 237 | 0 | yes |

### 1.3 Performances returned by `TB.extract`

`standalone_tb_extract.py` line 367 (`PERF_ORDER`), 16 entries (example: `LB/OneStageOpAmps/SimpleOpAmp13/example_run/`):
P, Voffset, icmr_min, icmr_max, vout_min, vout_max, dc_gain, ft, phaseMargin, CMRR, PSRR, SR_pos, SR_neg, area,
icmr_diff, vout_diff.

- Sizing rules: the per-topology `CONSTRAINTS` list of (rule, safety margin) at line 77, evaluated by `apply_rule`
  (line 297) and `compute_constraints` (line 340). Rule types: nInv / pInv, nSat / pSat, nLin / pLin, nREO / pREO,
  nFEVDS / pFEVDS, RGA, RGL, RGW, FEVa / FEVb, FECa / FECb, FEVGSa / FEVGSb (Graeb 2001 sizing rules, paper Sec. 2.3).
  A failed solve returns the sentinel INFINITY = 9999999999999 (line 51).
- Testbench conditions (`CombinedTestBench.cir`, SimpleOpAmp13): vdd 1.8 V (line 3), Cload 1 pF (line 4), ibias
  10 µA (line 5), sky130 `tt` from the release's own reduced library (line 7), temp = tnom = 27 °C (line 107);
  input pulse ±vdd/2, 0.5 µs wide, 1 µs period (line 26); DC sweep 0-1.8 V step 0.01 V for ICMR (line 127);
  AC dec 20, 1 Hz-1 GHz (line 135); PSRR and CMRR by `tf` (lines 153, 162); output swing sweep step 0.005 V
  (line 174); transient 1 ns step to 1 µs (line 190). `.spiceinit` leaves `num_threads` commented out.
- The archive CSVs store 12 metrics (FinalPOFfull header: dc_gain, ft, p, phasemargin, sr_neg, sr_pos, voffset,
  icmr_min, icmr_max, vout_min, vout_max, area); all_sims.csv adds cmrr, psrr, icmr_diff, vout_diff, one column per
  sizing rule, then feasible, rank, crowding_distance, nondominated, survived (`LBR/.../all_sims_head.csv` line 1).

### 1.4 Parameter bounds of the release's own search

- Not found. Searched: the paper (all sections and appendices), the Zenodo description, LOADBench-Scripts
  (commit 03cc4562, 2026-08-03: README.md, circuit_generation_coverage.py, inverse_sizing.py, optimization_helper.py,
  struct_matcher.py, topology_selection_eval.py; `INV/lb_scripts/`), and every per-topology member listed in 1.1.
  `optimization_helper.py` lines 62-75 hold only the hypervolume reference point (REF_POINT_DEFAULT).
- Observed, not published: ranges of the free parameters in the all_sims head (generations 0 to the last complete
  generation read; `INV/lb_release_summary.json`):

  - L 0.15-20.2 µm and W 0.42-1010 µm (all 101 topologies); C 0.2-10 pF (62 topologies with capacitor
    parameters); M = 1 in every row read, although every topology lists `param_m*` columns. The ranges are the same
    in generation 0 and over the whole head.
  - Free parameters per topology 11-54 (OneStage 11-38, TwoStage 17-45, ThreeStage 28-54, Symmetrical 23-44);
    linked parameters 5-29.

- Our env's bounds are our own: `LoadbenchEnv.BOUNDS` W 0.42-1000, L 0.15-30, M 1-100, I 0.01-1000, V 0-1.8,
  C 0.01-100, R 0.01-10000 (`dopt/families/t1_analog/records.py` lines 478-479). The W1 builder records the release
  ranges as "not published per parameter; observed ranges in all_sims"
  (`scripts/dopt/build_records.py` line 719, worktree con1-2m-rows-e5f775).

### 1.5 Specification per topology

- The paper states none. Table 2 lists one set of performance constraints applied to all topologies and
  "set loosely to avoid hindering exploration": Area ≤ 8000 µm², CMRR ≥ 40 dB, Av,DC ≥ 0 dB, ft ≥ 1000 Hz,
  ICMRmax ≥ 1.0 V, ICMRmin ≤ 1.1 V, P ≤ 1 W, 50° ≤ PM ≤ 90°, PSRR ≥ 40 dB, SRneg ≤ 0, SRpos ≥ 0, Vout,max ≥ 1.1 V,
  Vout,min ≤ 1.0 V, with 12 optimisation objectives (★ in Table 2) and the sizing-rule constraints.
- Search: NSGA-II in AIDA, population 1024, 1000 generations (Sec. 2.3, Sec. 3.4). The all_sims files hold 2048
  rows per generation in every topology read (1.2).
- Inverse sizing and topology selection use held-out Pareto points (FinalPOFtest) as queries; the inverse-sizing
  benchmark covers 15 op-amps (five each of 1-, 2- and 3-stage), each front of about 1024 points split 90 % / 10 %
  into training and test (Sec. 3.6).
- The paper's only stated expected result for one design: Appendix D.5, SimpleThreeStageOpAmp_SimpleOpAmp1_1_4
  with its example params.cir (P 0.001447018559781998, Voffset 0.00071989, icmr 0.4216533-1.0113, vout
  0.957661-1.658198, dc_gain 98.47120385038306, ft 7798252.781202488, PM 61.6774692653963, CMRR 63.3365, PSRR 63.4568,
  SR_pos 32386929.4, SR_neg −1078836455.3, area 7516.9465). Not re-run for this note.
- The paper states the testbench serves benchmarking, and that for concrete design it "should be optimized towards
  robustness instead"; the data may contain extreme Pareto points or time-domain behaviour the short transient did
  not catch (Sec. 2.2).
- Our W1 specifications are our own construction (gain and ft ≥ Pareto quantile q ∈ {0.2, 0.4, 0.6}, PM ≥ 60°,
  sizing rules met; `build_records.py` lines 554-560, 655, 704).

### 1.6 Archive designs re-solved on our ngspice 44.2 backend

From the W1 filled records (`/trace/scratch/biosimmlab/wxu2/dopt/data/records/T1_filled_loadbench.jsonl.gz`, our
reading of each start design against the archive row's stored values; `INV/lb_resolve_stats.py`,
`INV/lb_resolve_stats.json`). Archive values are rounded to 4 significant digits.

- 1,957 distinct start designs from 85 topologies; 1,775 compared; 182 returned no TB.extract output on our backend
  (all 182 are generation-0 repair starts with archive feasible = False, in 15 topologies, e.g.
  SimpleTwoStageOpAmp_SimpleOpAmp39_7 18, SimpleOpAmp12 16, SimpleOpAmp32 16; cause not diagnosed).
- Agreement within relative 1e-3, of 1,775: dc_gain 1,752; ft 1,745; P 1,774; PM 1,749; area 1,775; voffset 1,771;
  icmr_min 1,752; icmr_max 1,742; vout_min 1,441; vout_max 1,454; sr_pos 1,665; sr_neg 1,629. All five of gain, ft,
  P, PM and area: 1,741. All 12: 1,287. Within 1e-2: five-metric set 1,754, all 12: 1,420.
- Topologies whose every compared design matches on the five metrics: 66 of 85.
- Archive `feasible` (sizing rules and Table 2) against ours: 513 both true, 1,258 both false, 2 + 2 disagree
  (1,771 of 1,775 agree). Sizing rules alone (archive feasible vs our rules-only): 41 archive False / ours True.
- Pareto witnesses (W1 `ordinary` / `better`): 487 distinct; power within 1e-3 for 486; all 487 feasible on our
  backend under the sizing rules and the problem limits; median relative power difference 4.5e-12.
- The earlier record of 8/8 is superseded in scale by these 1,775 + 487 comparisons.

### 1.7 Seconds per call

Our backend, one core per call (`set num_threads=1`, `records.py` line 574), trace CPU: over the 1,957 start-design
solves median 6.42 s, mean 11.71 s, p90 29.70 s, max 96.80 s (`INV/lb_resolve_stats.json`, `solver_seconds`). The
fill summary over all 2,427 solves of the fill gives median 7.74 s. The paper gives no per-call time for its own
runs: not found.

---

## 2. AnalogGym (commit 0a9d1390; paper arXiv 2409.08534v1, ICCAD'24, read in full)

### 2.1 What is shipped

- `AG/AnalogGym/Amplifier/`: `spice_netlist/` 17 files (Qu_LEC_Pin_3 is 0 bytes, so 16 netlists), `design_variables/`
  21 files, `spectre_netlist/` 17, `schematic/` 17 PNG, `amp_spice_testbench/` (TB_Amplifier_ACDC.cir,
  TB_Amplifier_Tran.cir), `perf_extraction_amp.py` (345 lines).
- `AG/AnalogGym/Low Dropout Regulator/`: `ldo_spice_testbench/` (TB_LDO_ACDC/Tran and ldo_1, ldo_2,
  ldo_folded_cascode, ldo_simple _acdc/_tran), `design_variables/` (ldo_1, ldo_2, ldo_folded_cascode, ldo_simple,
  LDO_variables), `spice_netlist/` (<ldo>_vars.spice, <ldo>_dev_params.spice, LDO_netlist.txt),
  `perf_extraction_LDO.py` (201 lines).
- `AG/RGNN_RL/`: the RL environment (ckt_graphs.py 3460 lines, LDO_TB.py 739, 13 AMP_*.py, dev_params.py 321,
  main_AMP.py, main_LDO.py) with `simulations/` and `mosfet_model/`.
- Testbench include paths: the AnalogGym/ benches include `../mosfet_model/...` (amp ACDC line 12; LDO ACDC lines
  12-15) and the per-LDO benches include `../simulations/<ldo>.txt` and `../simulations/<ldo>_vars.spice` (e.g.
  ldo_1_acdc.cir lines 7, 19). Neither `Low Dropout Regulator/simulations` nor `Amplifier/mosfet_model` exists in the
  commit; `RGNN_RL/` has both directories.
- RGNN_RL ships benches for one amplifier only: `simulations/AMP_NMCF_ACDC.cir`, `AMP_NMCF_Tran.cir`. The other 12
  AMP_*.py (ACBC, AFFC, AZC, AZ, CFCC, DFCFC1, DFCFC2, IAC, NMCNR, PFC, RAFFC, SMC) reference
  `AMP_<name>_ACDC.cir` / `_Tran.cir` that are not in the commit.

### 2.2 Amplifier bench conditions, as written

| Item | `Amplifier/amp_spice_testbench/TB_Amplifier_ACDC.cir` / `_Tran.cir` | `RGNN_RL/simulations/AMP_NMCF_ACDC.cir` / `_Tran.cir` |
|---|---|---|
| Circuit included | HoiLee_AFFC_Pin_3 netlist + design variables (ACDC lines 6-7; Tran 7-8) | AMP_NMCF_Pin_3_HSPICE_130.txt (line 7) |
| Corner | sky130 `tt` (ACDC line 12) | `tt` (line 11) |
| Supply | 1.8 V (ACDC line 18) | 1.8 V |
| VCM | 0.25 × 1.8 = 0.45 V (lines 19, 25-26, 50) | as amp bench |
| Load | PARAM_CLOAD 500 pF (line 20) | 100 pF (ACDC line 21; Tran line 21) |
| Temperature | DC sweep −40 to 125 °C step 0.1 (line 88); TC = pp / avg / 165 (lines 74-78); power and vos at 25 °C (lines 80-84) | −40 to 125 °C step 1 (line 88); power in mW (lines 97-98) |
| AC | dec 10, 0.1 Hz-1 GHz (line 91); gain, CMRR, PSRR read at 0.1 Hz | dec 10, 0.1 Hz-1 GHz (line 105) |
| Transient step | input 0.3 → 0.5 V at 1 µs, width STEP_TIME = 10 / GBW_ideal with GBW_ideal 5e4 → 200 µs (Tran lines 21-24, 51); tran 1 µs step to 401 µs (line 67); SR from the 0.4 V crossing, sr = 0.1 / t (lines 55-63) | same structure, Cload 100 pF |
| Settling threshold | d0 = 0.01 (`perf_extraction_amp.py` line 120) | same extractor family |
| Noise | no `.noise` analysis in any shipped .cir; no noise band stated: not found | not found |

- Per-topology defaults in `design_variables/<topology>` (CURRENT_0_BIAS, CLOAD, VCM): e.g. Leung_NMCF_Pin_3 20 µA,
  CLOAD 10 pF, VCM 300 mV; HoiLee_AFFC 20 µA, 100 pF, 300 mV; Peng_IAC 1.25 µA, 150 pF, 240 mV; Yan_AZ CLOAD 15 nF.
  The test benches use their own `PARAM_CLOAD` and `VCM_ratio`; no reference from the benches to the
  `CLOAD` / `VCM` names in these files was found.

### 2.3 LDO bench conditions, as written

| Bench (`Low Dropout Regulator/ldo_spice_testbench/`) | Circuit | Supply | Vref | Load max / min | Line sweep (LNR) | Load sweep (LR) | Dropout sweep | vos expression |
|---|---|---|---|---|---|---|---|---|
| TB_LDO_ACDC.cir (RGNN_RL/simulations/LDO_TB_ACDC.cir is the same bench plus a dropout sweep) | Basic_LDO, `spice_netlist/LDO_netlist.txt` (line 7) | 1.8 V (21) | 0.4 V (22) | 55 mA / 5 mA (23, 79, 91) | 1.62-1.98 V step 0.01; LNR = pp / avg / 0.36 (80-97) | 5-55 mA step 0.1 mA; LR = pp / avg / 50 m (102-108) | not in this bench; RGNN_RL copy lines 78-88: VDD 1-3 V at both loads | vout − 4 × 0.4 (120, 124) |
| ldo_1_acdc.cir | ldo_1 (line 7) | 1.8 V (20) | 0.4 V (21) | 100 mA / 1 mA (22, 78, 84) | 1.62-1.98 V; /0.36 (91-108) | 1-100 mA step 0.1 mA; /99 m (113-119) | VDD 1-3 V at both loads (78-85) | vout − 4 × 0.4 (134) |
| ldo_2_acdc.cir | ldo_2 (line 7) | 1.8 V (20) | 1.6 V (21) | 100 mA / 1 mA (22) | as ldo_1 | as ldo_1 | as ldo_1 | vout − 4 × 1.6 (134) |
| ldo_folded_cascode_acdc.cir | ldo_folded_cascode (line 7) | 2 V (20) | 1.8 V (21) | 10 mA / 10 µA (22, 85, 91) | 1.8-2.2 V; /0.4 (98-115) | 10 µA-10.001 mA step 1 µA; /9.99 m (120-126) | 1-3 V (86, 92) | vout − 4 × 1.8 (141) |
| ldo_simple_acdc.cir | ldo_simple (line 7) | 2 V (20) | 1.8 V (21) | 10 mA / 10 µA (22, 78, 84) | 1.8-2.2 V; /0.4 (91-108) | as folded cascode (113-119) | 1-3 V (79, 85) | vout − 4 × 1.8 (134) |

- Power: −I(VDD) × supply at max and min load (TB_LDO_ACDC lines 112, 116; ldo_1 124, 129; folded cascode and simple
  × 2, lines 131/136 and 124/129). In the netlist as written the load current source sits on the regulator output
  (RGNN_RL LDO_TB_ACDC.cir lines 68-69), so the measured supply current includes it (reading of the netlist, not
  simulated).
- AC: dec 10, 0.1 Hz-1 GHz at both loads (TB_LDO_ACDC lines 131, 142); PSRR and loop gain read at 0.1 Hz; GBW and PM at
  the 0 dB crossing (RGNN_RL copy lines 141-161).
- Transient: load pulse at 1 µs, width 0.25 × STEP_TIME, STEP_TIME = 10 / GBW_ideal (TB_LDO_Tran.cir lines 27, 57);
  tran 10 ns to 100 µs (line 67); undershoot = min over 0-50 µs, overshoot = max over 50-100 µs (lines 68-69);
  same lines 26 / 56 / 65-68 in ldo_1_tran.cir and 26 / 55 / 65-67 in ldo_simple_tran.cir.
- No temperature sweep and no noise analysis in any LDO bench: not found.
- ldo_folded_cascode and ldo_simple: output `Vreg` tied back to the inverting input (unity feedback) while vos
  subtracts 4 × 1.8 = 7.2 V with a 2 V supply; ldo_2's vos subtracts 6.4 V with a 1.8 V supply (lines as in the table).
  ldo_folded_cascode adds bias inputs Vb1, Vb2; ldo_simple adds Vb (`design_variables/ldo_simple.txt` line 1,
  `spice_netlist/ldo_simple_vars.spice` line 7: Vb = 1.2).

### 2.4 `RGNN_RL/LDO_TB.py`: units, bounds, and which circuit

- Circuit: `CktGraph = GraphLDOtestbench` (LDO_TB.py line 19); the netlist is Basic_LDO in
  `RGNN_RL/simulations/LDO_TB.txt`, identical (blank lines aside) to `AnalogGym/Low Dropout Regulator/spice_netlist/
  LDO_netlist.txt` (checked with diff). Device list (`ckt_graphs.py` lines 216-245): M0-M11, M24 pfet_01v8 (M10
  pfet_01v8_lvt), M12-M22 nfet_01v8, Ib, C0 and CL as cap_mim_m3_1. It is not ldo_1, ldo_2, ldo_folded_cascode or
  ldo_simple.
- Benches run: `LDO_TB_ACDC.cir`, `LDO_TB_Tran.cir` (LDO_TB.py lines 103-104); variables written to
  `LDO_TB_vars.spice` (lines 90-98); initial action lines 42-50.
- Bounds (`ckt_graphs.py` lines 337-357), in the netlist's units (W, L in µm as sky130 subcircuit parameters):
  six device groups M0 (bias pmos), M8 (gm1), M10 (gm2), M_power (M11), M17 (bias nmos), M21 (load2), each
  W 1-10, L 0.5-5, M 1-50 except M_power M 100-1000; Ib 1-30 µA; M_C0 1-30 and M_CL 1-100 multiples of a
  30 × 30 µm MIM cap (lines 323-335; C per unit 30·30·2 fF + 60·0.38 fF = 1.823 pF, so CL 1.82-182 pF).
- Constants: Vout 1.6 V, Vref 0.4 V, Vdd 1.8 V, r1 300 kΩ, r0 100 kΩ (lines 362-367).
- Targets (lines 371-382): LDR 0.1, LNR 0.01, Power_maxload 9e-5, Power_minload 9e-6, vos 2e-3, PSRR −40 dB,
  GBW 2e6, PM 60°, undershoot 0.1, overshoot 0.1. Units are not written next to the targets; the matching bench
  quantities are LR and LNR as in 2.3 (ratios), Power in W (−I × 1.8), vos in V, GBW in Hz, under/overshoot in V.
- Reward (LDO_TB.py lines 481-593): each term min((target − value) / (target + value), 0) (PSRR, GBW, PM with the sign
  reversed); load cases are max load and min load for LNR, power, vos, PSRR, GBW and PM; when the sum is ≥ 0 the
  reward adds the CL area score and 10 (lines 592-593).

### 2.5 RL environment targets for the amplifiers (`RGNN_RL/ckt_graphs.py`)

All graphs: W 0.5-10 µm, L 0.5-5 µm, M 1-50 (output device M 100-500; TCFC and ASMIHF 1-100), Ib 1-30 µA (TCFC
1-50 µA), compensation caps 1-30 (some 1-40 or 1-50) multiples of the 1.823 pF MIM unit, Vdd 1.8 V.

| Graph class (lines) | CL (pF) | Gain | PSRR+ / PSRR− / CMRR | vos | TC | Ts | FOML | FOMS | Area | Power | GBW | SR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GraphAMPNMCF (8-197) | 100 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 160 | 300 | 150 | 0.3 | 1.2 MHz | 0.6 |
| GraphAMPDFCFC1 (384-585) | 100 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 400 | 300 | 80 | 0.3 | 1.05 MHz | 1.3 |
| GraphAMPDFCFC2 (586-788) | 100 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 500 | 1200 | 80 | 0.25 | 4 MHz | 1.25 |
| GraphAMPNMCNR, first (789-979) | 100 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 125 | 300 | 400 | 0.4 | 1.2 MHz | 0.5 |
| GraphAMPNMCNR, second (980-1179) | 100 | 140 | −90 | 0.06 mV | 10 ppm | 1 µs | 200 | 833 | 160 | 0.3 | 2.5 MHz | 0.6 |
| GraphAMPSMC (1180-1357) | 120 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 200 | 600 | 80 | 0.2 | 1.5 MHz | 0.4 |
| GraphAMPPFC (1358-1546) | 130 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 175 | 450 | 200 | 0.3 | 1 MHz | 0.4 |
| GraphAMPACBC (1547-1755) | 500 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 1000 | 2500 | 80 | 0.2 | 1 MHz | 0.4 |
| GraphAMPCFCC (1756-1936) | 500 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 2000 | 10000 | 80 | 0.2 | 4 MHz | 0.8 |
| GraphAMPAFFC (1937-2150) | 120 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 1320 | 1200 | 80 | 0.2 | 2 MHz | 2.2 |
| GraphAMPIAC (2151-2391) | 150 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 720 | 2100 | 80 | 0.25 | 3.5 MHz | 1.2 |
| GraphAMPTCFC (2392-2596) | not set | 130 | −90 / −90 / −80 | 0.04 mV | 1 ppm | 5 µs | not set | not set | not set | 2e2 | 1 MHz | 4e5 |
| GraphAMPASMIHF (2597-2792) | not set | 130 | −90 / −90 / −80 | 0.04 mV | 1 ppm | 5 µs | not set | not set | not set | 2e2 | 1 MHz | 4e5 |
| GraphAMPRAFFC (2793-2982) | 500 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 2000 | 2000 | 150 | 0.3 | 1.2 MHz | 1.2 |
| GraphAMPAZ (2983-3205) | 15000 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 5000 | 250000 | 80 | 0.3 | 5 MHz | 0.1 |
| GraphAMPAZC (3206-3461) | 18000 | 130 | −80 | 0.06 mV | 10 ppm | 1 µs | 10800 | 108000 | 80 | 0.5 | 3 MHz | 0.3 |

- PM target 60° in every class that sets one. GraphAMPNMCNR is defined twice; Python keeps the second definition.
- The CL values equal Table 6's C_Load for the same topology (2.6), except that the only shipped RL bench (NMCF) uses
  100 pF and the generic AnalogGym bench 500 pF.

### 2.6 Paper: Table 6 baselines, Eq. 5 and Eq. 6, Table 7

Table 6 (page 6, "baseline performances ... under the worst case of PVT variations"; read from the page image).
Shared by all rows: PM 45-90°, PSRR −60 dB, CMRR −60 dB, vn 0.5 mVrms, vos 0.1 mV, TC 50 ppm/°C, Ts 5 µs; Gain 90 dB
(Cascode_Miller 60 dB). Per row: C_Load (pF), FOML (V/µs·pF/mW), FOMS (MHz·pF/mW), Active Area (mm² as printed).

| Table 6 row | C_Load | FOML | FOMS | Area | Shipped netlist (`Amplifier/spice_netlist/`) |
|---|---|---|---|---|---|
| Cascode_Miller | 10 | 30 | 100 | 100 | no (design_variables only) |
| Alfio_RAFFC | 500 | 1000 | 1000 | 200 | yes |
| Fan_SMC | 120 | 100 | 500 | 100 | yes |
| HoiLee_AFFC | 120 | 800 | 500 | 100 | yes |
| Leung_DFCFC1 | 100 | 300 | 200 | 100 | yes |
| Leung_DFCFC2 | 100 | 400 | 1000 | 100 | yes |
| Leung_NMCF | 100 | 60 | 200 | 200 | yes |
| Leung_NMCNR | 100 | 20 | 200 | 500 | yes |
| Peng_ACBC | 500 | 100 | 300 | 100 | yes |
| Peng_IAC | 150 | 500 | 1500 | 100 | yes |
| Qu_AZC | 18000 | 5000 | 60000 | 100 | file named Qu2017_AZC_Pin_3 |
| Qu_LEC | 500 | 1000 | 10000 | 100 | file present, 0 bytes |
| Ramos_PFC | 130 | 50 | 100 | 300 | yes |
| Sau_CFCC | 500 | 1000 | 5000 | 100 | yes |
| Song_DACFC | 800 | 500 | 1000 | 100 | yes |
| Yan_AZ | 15000 | 500 | 100000 | 100 | yes |

- Shipped without a Table 6 row: Peng_TCFC_Pin_3 and Tan_CLIA_Pin_3 (netlists); Cascode_Null_Pin_1,
  Davide_ASMIHF_Pin_3 and TwoSt_SMCNR_Pin_2 (design_variables only).
- Eq. 5 (single-objective; GCNRL, WEIBO, cVTSBO): max FOML + FOMS s.t. 45° ≤ PM ≤ 90°, Gain > 100 dB, Ts < 1 µs,
  PSRR < −60 dB, CMRR < −60 dB, vn < 1 mVrms, vos < 0.5 mV, TC < 100 ppm/°C, Area < 500 mm², C_Load = 100 pF.
- Eq. 6 (multi-objective; SMEA, MTEA): max {FOML, FOMS, Gain, Area⁻¹, Ts⁻¹, CMRR, PSRR} s.t. 45° ≤ PM ≤ 90°,
  vn < 1 mVrms, vos < 0.5 mV, TC < 100 ppm/°C, C_Load = 100 pF.
- Both equations apply to the four case-study amplifiers NMCNR, NMCF, DFCFC1, DFCFC2 at C_Load = 100 pF. Eq. 7 gives
  the search ranges W 0.2-10 µm, L 0.13-1 µm, M 1-100, C 1-100 pF, R 0.1-1000 kΩ, Ibias 1-40 µA; Eq. 8 the four PVT
  corners (SS, 1.08 V, −25 °C), (FF, 1.32 V, 125 °C), (SF, 1.32 V, −25 °C), (FS, 1.08 V, 125 °C) used for Table 8. Each
  algorithm was run ten times; Tables 7 and 8 give averages; 1000-simulation budget (Sec. 4.1).
- Table 7 (single-objective) against the Eq. 5 limits that Table 7 reports (FOML/FOMS are objectives):

| Topology | Algorithm | PM | Gain | PSRR | CMRR | vn | vos | TC | Ts (µs) | Area | Eq. 5 limits failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NMCF | GCNRL | 62.2 | 121.6 | −72.3 | −72.4 | 0.12 | 0.05 | 15.2 | 9.7 | 142.5 | Ts |
| NMCF | WEIBO | 54.6 | 126.7 | −71.5 | −74.8 | 0.08 | 0.06 | 10.4 | 8.3 | 156.2 | Ts |
| NMCF | cVTSBO | 59.5 | 137.2 | −70.3 | −69.4 | 0.04 | 0.03 | 4.6 | 3.6 | 139.7 | Ts |
| NMCNR | GCNRL | 71.6 | 119.4 | −68.2 | −74.6 | 0.5 | 0.5 | 44.5 | 18.2 | 332.4 | Ts, vos (0.5 not < 0.5) |
| NMCNR | WEIBO | 63.2 | 116.2 | −65.2 | −51.6 | 0.3 | 0.4 | 19.6 | 12.5 | 302.4 | Ts, CMRR |
| NMCNR | cVTSBO | 60.3 | 123.4 | −58.3 | −46.2 | 0.6 | 0.5 | 27.2 | 14.2 | 245.6 | Ts, PSRR, CMRR, vos |
| DFCFC1 | GCNRL | 65.2 | 107.5 | −72.4 | −63.7 | 0.3 | 0.4 | 12.5 | 19.6 | 104.5 | Ts |
| DFCFC1 | WEIBO | 53.1 | 124.3 | −59.5 | −68.2 | 0.5 | 0.4 | 10.6 | 13.9 | 114.6 | Ts, PSRR |
| DFCFC1 | cVTSBO | 59.4 | 127.1 | −66.2 | −67.5 | 0.4 | 0.2 | 4.4 | 16.4 | 84.1 | Ts |
| DFCFC2 | GCNRL | 67.4 | 112.6 | −52.4 | −57.3 | 0.9 | 0.9 | 37.2 | 36.5 | 112.6 | Ts, PSRR, CMRR, vos |
| DFCFC2 | WEIBO | 59.7 | 109.5 | −67.4 | −60.3 | 0.5 | 0.6 | 12.6 | 39.4 | 104.5 | Ts, vos |
| DFCFC2 | cVTSBO | 60.2 | 128.5 | −54.8 | −53.6 | 0.4 | 0.7 | 10.4 | 28.1 | 86.3 | Ts, PSRR, CMRR, vos |

  No Table 7 design meets Eq. 5 in full: every reported Ts is 3.6-39.4 µs against Ts < 1 µs. Leaving Ts aside, five of
  12 meet all other limits (NMCF ×3, DFCFC1 GCNRL and cVTSBO).
- Table 8 (multi-objective, worst case over Eq. 8) against Eq. 6: PM, vn and TC within limits in all eight; vos fails
  (not < 0.5 mV) for NMCNR SMEA 0.6, DFCFC1 SMEA 0.5 and MTEA 0.6, DFCFC2 MTEA 0.5; four of eight meet Eq. 6 (NMCF SMEA
  and MTEA, NMCNR MTEA, DFCFC2 SMEA).
- Against Table 6's baselines (vos 0.1 mV, Ts 5 µs, TC 50, vn 0.5): none of the Table 7 rows has Ts ≤ 5 µs except
  NMCF cVTSBO (3.6); vos ≤ 0.1 mV only in the three NMCF rows.

---

## 3. frame3d2 against the classical sizing trusses

Code: `T3/legacy/domains/frame3d2.py` (2046 lines), with constants and the geometry builder from
`T3/legacy/domains/frame3d.py`. The T3 family wraps it unchanged (`T3/env.py` line 22 imports it; `make_problem`
lines 482-538 draws frame3d2 problems of the heavy load class). Published definitions: LIT_problem_validity_t3t4_20261211.md
section A1 (10-, 25-, 72-, 200-bar).

### 3.1 Element by element

| Element of the published definition | What frame3d2 does (file:line) | 10-bar | 25-bar | 72-bar | 200-bar |
|---|---|---|---|---|---|
| Pin-jointed, axial-only members | Direct stiffness of a pin-jointed space truss, 3 translational DOF per node, member stiffness E·A/L (frame3d2.py 9-11, 492-552) | yes | yes | yes | yes |
| Published node coordinates and member connectivity | Geometry comes only from `Frame3DDomain._build(family, n_bay, width, pitch)`, families tower / cantilever / bridge (frame3d2.py 316-488, frame3d.py 82-129); `load(spec)` takes no node or member list (frame3d2.py 874-901) | no | no | no | no |
| Supports | A support node is fixed in x, y and z (frame3d2.py 409-411); no per-DOF restraint. A planar truss in this 3-D solver leaves every free node without out-of-plane stiffness, which the solver flags as a mechanism (frame3d2.py 533-544) | no (planar) | pinned base nodes: same kind | pinned base nodes: same kind | no (planar) |
| Linked area groups | Every member is its own variable; `set` and `get` act on one member index (frame3d2.py 976-1033); no grouping anywhere in the module | none needed | no (8 groups) | no (16 groups) | no (29 groups) |
| Several load cases | One loading per problem, built from the family (frame3d2.py 417-442) plus an optional extra point load; the three right-hand sides (460-461) are components of that one loading for the stochastic rotation; `evaluate` uses one realisation (942-944); docstring line 176 | case 1 or case 2 alone only | no (2 cases) | no (2 cases) | no (3 cases) |
| Load magnitudes and positions as published | Loads are fixed by family rules and `load_n` (frame3d2.py 417-439); arbitrary nodal loads are not an input, except one `extra_load` node and vector (440-442) | no | no | no | no |
| Displacement limits per node and per component | One scalar: the largest Euclidean norm of nodal displacement over all nodes (frame3d2.py 944) against one limit `maximum_max_deflection_m` (750) | no (±2 in per component) | no (±0.35 in) | no (0.25 in, top nodes, x and y only) | none in definition |
| Stress limit, same in tension and compression | `minimum_fos_yielding` on σ_y / |N/A| (frame3d2.py 565-571); the threshold is a per-problem goal (706-710, 1048-1049), so σ_allow = σ_y / threshold is settable; σ_y comes from the material table | ±25 ksi: settable only through the threshold on a table material | no | ±25 ksi: as 10-bar | 10 ksi: as 10-bar |
| Different tension / compression limits; fixed per-group compressive limits | One symmetric check on |N| (frame3d2.py 566-567); no per-member or per-group limit | n/a | no (40 ksi tension; 8 compressive values) | n/a | n/a |
| No buckling constraint | Euler buckling FOS is always computed for compression members (frame3d2.py 568-571) but is a constraint only through the goals `minimum_fos_buckling` and `maximum_fos_shortfall`; the shortfall uses the fixed FOS_TARGET 1.5 and includes buckling (585-589) | goals can omit it | n/a | goals can omit it | goals can omit it |
| Design variable = cross-sectional area | Variable is the outer radius of a tube with wall 0.2 r; A = 0.36 π r², I = 0.1476 π r⁴ (frame3d.py 46-48); radius rounded to 1e-5 m (frame3d2.py 311-312). Area maps one-to-one to r inside the bounds below | via r | via r | via r | via r |
| Minimum area | r ∈ [0.004, 0.12] m for every problem (frame3d.py 50; frame3d2.py 1035-1037), i.e. A ∈ [0.0281, 25.24] in²; no per-problem bound | 0.1 in² inside range, but not settable as the bound | 0.01 in² below 0.0281: no | 0.1 in²: as 10-bar | not stated in A1 |
| Material properties as published | Fixed table: 6061-T6 (E 68.9 GPa, σ_y 276 MPa, ρ 2700), S355 (210 GPa, 355 MPa, 7850), Ti-6Al-4V (113.8 GPa, 880 MPa, 4430) (frame3d2.py 261-266); no per-problem E or ρ | E 10,000 ksi = 68.95 GPa (table 68.9); ρ 0.1 lb/in³ = 2768 kg/m³ (table 2700) | as 10-bar | as 10-bar | E 30,000 ksi = 206.8 GPa (S355 210); ρ 0.283 lb/in³ = 7833 kg/m³ (S355 7850) |
| Objective = weight | Mass = Σ ρ A L over installed members, kg (frame3d2.py 507) | same form, SI | same form | same form | same form |
| Units | SI throughout (m, Pa, kg; docstring 65-79) | converted only | converted only | converted only | converted only |

### 3.2 What the solver lacks for these four problems, as published

1. An input path for given node coordinates, member connectivity and supports (only the three generated families).
2. Per-DOF support restraints (needed for the planar 10- and 200-bar trusses).
3. Linked design-variable groups.
4. More than one load case, with every constraint checked in every case; arbitrary nodal loads.
5. Displacement limits per node and per component, on chosen nodes.
6. Separate tension and compression stress limits, and fixed compressive limits per group.
7. Per-problem material constants (E, ρ, allowable stress); only the three-entry table exists.
8. Area bounds per problem; the global radius bounds exclude areas below 0.0281 in² and above 25.24 in².

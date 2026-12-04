# Round-2 rows (drc j2950, 2026-12-04 09:59; copy of /home/wxu/dopt_9b/rows_r2/rows_r2.report.md)

All eligible rows of the 200 Flash v4 train episodes (rows_v4 rules, no 750 cap, 9B tokenizer). Built without drc's
replay step (rows_noreplay.py): drc's XFOIL replay of T2 diverged from the trace results in 44 of 50 episodes (one T3
episode too); the eligible counts below equal rows_v4's trace build exactly.
Cause (harness session, 12-04; drc /storage/wxu/dopt/runs/t2_machine): the first mismatch is the design key (hash of the
full-precision design), from last-bit CST geometry differences between CPU-dispatched numpy/OpenBLAS and libm on drc
(Sapphire Rapids) and trace (Zen 3); objective, CL/CM/CD, transition points, reading text, feasibility and failure text
are identical. With the bundle's env_pinned.sh, drc replays T2 and T3 50/50 bitwise.

| family | eligible (repair / improve) | eligible in rows_v4's trace build | over 65,536 tokens dropped (repair) | kept (repair / improve) | already in round 1 / new | tokens kept | total tokens p50 / p90 / max |
|---|---|---|---|---|---|---|---|
| T1 | 1784 (256 / 1528) | 1784 | 0 (0) | 1784 (256 / 1528) | 750 / 1034 | 39.5M | 22327 / 29763 / 39544 |
| T2 | 1974 (89 / 1885) | 1974 | 0 (0) | 1974 (89 / 1885) | 750 / 1224 | 22.6M | 11130 / 17028 / 25846 |
| T3 | 1890 (131 / 1759) | 1890 | 164 (0) | 1726 (131 / 1595) | 687 / 1039 | 67.0M | 36263 / 56393 / 65038 |
| T4 | 1855 (63 / 1792) | 1855 | 0 (0) | 1855 (63 / 1792) | 750 / 1105 | 26.2M | 14009 / 19823 / 31761 |
| all | 7503 | | 164 | 7339 | 2937 / 4402 | 155.3M | |

Round 1: 2937 rows, 59.6M tokens in 22430 s = 2658 tokens/s (wall, incl. load and saves). One pass over the kept rows:
155.3M tokens = 16.2 h at that rate; 459 optimizer steps of 16 rows.

Over 14 h: even cap of 1559 rows per family (strata order: repair first, then improve, round-robin over groups and
decision-index bins) -> 6236 rows, 133.9M tokens, 14.0 h; left out per family: T1 225, T2 415, T3 167, T4 296.
The capped set holds all 2,937 round-1 rows (they lead the same strata order) and 3,299 new rows (T1 809, T2 809,
T3 872, T4 809).

Round 2 (run2): init run1e1c/final, AdamW restarted, lr peak 1e-4, 10 warm-up steps, cosine to 0 at step 390; 16 rows
per step; started 09:59:38.

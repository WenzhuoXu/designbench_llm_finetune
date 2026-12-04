# Round-3 rows (drc j2967, 2026-12-04 15:51; copy of /home/wxu/dopt_9b/rows_r3/rows_r3.report.md)

Source: the 649-episode Flash 9B teacher set (trace job 777545; Drive gdrive:dopt_backup/trace/scratch/dopt/runs/harness/flash9b,
copied and checked with rclone). All 649 episodes are new seeds (s1-s3, s101-s104) on the same 200 v4 train problems as
the round-1/2 episodes (seed s0). Rows built with the rows_v4 rules (strata balance, heldout problems and groups of all
four families excluded, no cap), 9B tokenizer, DOPT_CODE=$W/repo_meas, without drc's replay step (replay verified on
trace: 649/649, 0 mismatches). Then the 1,103 round-2 rows its 14 h cap left out were added.
rows_r3.jsonl: 13,578 rows, sha1 5d176e3ce9b1.

| family | eligible new (repair / improve) | trace supply | over 65,536 dropped | kept new (repair / improve) | left out of round 2, added (repair) | rows | tokens | total tokens p50 / p90 / max |
|---|---|---|---|---|---|---|---|---|
| T1 | 2737 (974 / 1763) | 2737 | 0 | 2737 (974 / 1763) | 225 (0) | 2962 | 62.5M | 20973 / 29293 / 38779 |
| T2 | 3468 (330 / 3138) | 3468 | 0 | 3468 (330 / 3138) | 415 (0) | 3883 | 42.8M | 10704 / 16813 / 26286 |
| T3 | 2985 (346 / 2639) | 2985 | 0 | 2985 (346 / 2639) | 167 (0) | 3152 | 118.4M | 35391 / 56486 / 64217 |
| T4 | 3285 (255 / 3030) | 3285 | 0 | 3285 (255 / 3030) | 296 (0) | 3581 | 47.7M | 12877 / 19806 / 47198 |
| all | 12475 | 12475 | 0 | 12475 | 1103 | 13578 | 271.5M | |

New rows that repeat a round-1/2 (episode, decision) key: 0. One pass: 13,578 rows, 849 optimizer steps of 16 rows,
271.5M tokens = 28.5 h at 2,650 tokens/s (round 2's measured wall rate).

Round 3 (run3, drc j2968): init run2/final, AdamW restarted, one pass; waits for run3/GO (peak lr and warm-up),
written after the round-2 seed-0 evaluation has been read.

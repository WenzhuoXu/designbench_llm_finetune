# Row check result (drc j2946, 2026-12-04 09:24; copy of /home/wxu/dopt_9b/rowcheck/rowcheck.md)

Environment outcome of each SFT target action in its Flash source episode (join on episode_id + decision index j;
3,000 / 3,000 rows matched on both the call number and the ACTION text).

| family | rows_v4 rows | solve | refused | other | rows_9b rows | refused |
|---|---|---|---|---|---|---|
| T1 | 750 | 750 | 0 | 0 | 750 | 0 |
| T2 | 750 | 742 | 0 | 8 divergence | 750 | 0 |
| T3 | 750 | 750 | 0 | 0 | 687 | 0 |
| T4 | 750 | 750 | 0 | 0 | 750 | 0 |

All decisions of the 200 Flash source episodes, for comparison:

| family | decisions | solve | refused | malformed | revisit | divergence | refused share | clearance < 1 mm | clamp zone | other refusal |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 2007 | 1987 | 12 | 1 | 7 | 0 | 0.006 | 0 | 0 | 12 (out-of-range values) |
| T2 | 2001 | 1971 | 11 | 0 | 1 | 18 | 0.005 | 0 | 0 | 11 (surfaces cross, ranges) |
| T3 | 2015 | 1995 | 4 | 0 | 15 | 1 | 0.002 | 0 | 0 | 4 |
| T4 | 2167 | 1857 | 113 | 11 | 186 | 0 | 0.052 | 65 | 29 | 19 (pad / keep-out overlaps) |

T4 refused share per decision: Flash source 5.2%, base 9B 19.7%, SFT 9B 36.9% (seed-0 heldout); no refused action is a
supervised target.

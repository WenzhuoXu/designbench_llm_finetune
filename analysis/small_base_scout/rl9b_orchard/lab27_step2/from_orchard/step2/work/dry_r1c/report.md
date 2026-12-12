# lab27 step 2 rows (amended 12-12): dry-run report

## T4 states

| round | T4 states | both 27B continuations above every cs3 sibling | either sample (information) | no-difference expectation, both rule (1/15) |
|---|---|---|---|---|
| r1 | 400 | 80 | 202 | 26.7 |

Continuations 160; end incumbent made inside the window: 160; window replies 986; on the PARENT path 570.

## Screened T4 rows after each step (round x calls left)

| step | r1 6-10 | r1 11-20 | r1 21-30 | r1 31-39 | r1 | all |
|---|---|---|---|---|---|---|
| S_both_rule_replies | 110 | 354 | 278 | 244 | 986 | 986 |
| P_parent_path | 61 | 188 | 159 | 162 | 570 | 570 |
| E1_kind | 61 | 188 | 159 | 162 | 570 | 570 |
| E2_forced_close | 58 | 181 | 150 | 158 | 547 | 547 |
| E3_empty | 58 | 181 | 150 | 158 | 547 | 547 |
| A1_finish_reason | 58 | 181 | 150 | 158 | 547 | 547 |
| A2_special_tokens | 58 | 181 | 150 | 158 | 547 | 547 |
| A3_language_mixing | 58 | 181 | 150 | 158 | 547 | 547 |
| A4_self_naming | 58 | 181 | 150 | 158 | 547 | 547 |
| A5_9b_lengths | 58 | 181 | 150 | 158 | 547 | 547 |
| E4_over_65536 | 58 | 181 | 150 | 158 | 547 | 547 |
| E5_duplicate | 58 | 181 | 150 | 158 | 547 | 547 |
| H_context_hash | 58 | 181 | 150 | 158 | 547 | 547 |

Rows failing the context-hash rule: 0

## Thinking length of the kept rows

27B token count: p25 1227 / median 2115 / p75 3512 (mean 2595); 9B token count: p25 1228 / median 2116 / p75 3513 (mean 2596).
Forced-close share before exclusion: 0.055 of the both-rule replies, 0.04 after the PARENT-path rule.

## Round composition

| cell | rows | tokens | supervised tokens |
|---|---|---|---|
| T4 improve (screened 27B) | 547 | 8.5 M | 1.50 M |
| T1 improve (rows_r3) | 1988 | 45.1 M | 6.34 M |
| T1 repair (rows_r3) | 974 | 17.5 M | 4.27 M |
| T2 improve (rows_r3) | 3553 | 41.0 M | 8.59 M |
| T2 repair (rows_r3) | 330 | 1.8 M | 0.74 M |
| T3 improve (rows_r3) | 2806 | 110.3 M | 10.59 M |
| T3 repair (rows_r3) | 346 | 8.2 M | 1.13 M |
| T4 improve (rows_r3) | 3326 | 45.7 M | 6.99 M |
| T4 repair (rows_r3) | 255 | 2.0 M | 1.04 M |
| all | 14125 | 280.0 M | 41.18 M |

Screened rows: 0.039 of rows, 0.030 of tokens, 0.037 of supervised tokens; T4 improve cell (screened + rows_r3): 0.274 of rows; 883 steps of 16.

rows_r3 supply (family|phase): T1|improve 1988, T1|repair 974, T2|improve 3553, T2|repair 330, T3|improve 2806, T3|repair 346, T4|improve 3326, T4|repair 255

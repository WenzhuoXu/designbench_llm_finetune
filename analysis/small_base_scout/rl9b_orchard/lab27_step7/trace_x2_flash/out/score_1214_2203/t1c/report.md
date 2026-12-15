# lab27 step 6, T1pub rows: report

Score dir: /trace/scratch/biosimmlab/wxu2/dopt/flash_x2/score_1214_2203

| circuit | phase | states scored | both rule | either sample | rows kept | tokens |
|---|---|---|---|---|---|---|
| Alfio_RAFFC | improve | 5 | 2 | 3 | 12 | 290022 |
| Alfio_RAFFC | repair | 63 | 8 | 41 | 34 | 573216 |
| HoiLee_AFFC | improve | 14 | 5 | 7 | 24 | 453679 |
| HoiLee_AFFC | repair | 54 | 2 | 25 | 13 | 200848 |
| Leung_DFCFC1 | improve | 4 | 1 | 3 | 5 | 98772 |
| Leung_DFCFC1 | repair | 64 | 9 | 38 | 48 | 734832 |
| Leung_DFCFC2 | improve | 52 | 13 | 29 | 76 | 1273864 |
| Leung_DFCFC2 | repair | 16 | 5 | 8 | 32 | 347734 |
| Leung_NMCF | improve | 19 | 3 | 11 | 16 | 334732 |
| Leung_NMCF | repair | 49 | 14 | 33 | 95 | 1299991 |
| Leung_NMCNR | repair | 68 | 5 | 26 | 22 | 307692 |
| Qu2017_AZC | repair | 68 | 20 | 49 | 72 | 1140970 |
| Ramos_PFC | improve | 52 | 9 | 17 | 52 | 974134 |
| Ramos_PFC | repair | 16 | 3 | 8 | 19 | 227534 |
| Yan_AZ | repair | 68 | 14 | 37 | 54 | 830502 |
| all | | 612 | 113 | 335 | 574 | 9088522 |

P rule: held. Continuations 226; end held design taken as the min-V node (no incumbent) 98; end held design made inside the window 226; window replies 1361; on the PARENT path 709.

## Rows after each step

| step | rows after | dropped by the step |
|---|---|---|
| S_both_rule_replies | 1361 |  |
| P_parent_path | 709 | 652 |
| E1_kind | 709 | 0 |
| E2_forced_close | 709 | 0 |
| E3_empty | 709 | 0 |
| A1_finish_reason | 709 | 0 |
| A2_special_tokens | 709 | 0 |
| A3_language_mixing | 709 | 0 |
| A4_self_naming | 709 | 0 |
| A5_9b_lengths | 606 | 103 |
| E4_over_65536 | 606 | 0 |
| E5_duplicate | 606 | 0 |
| H_context_hash | 606 | 0 |
| R1_shipped_prompt | 606 | 0 |
| R2_reply_unchanged | 606 | 0 |
| R3_env_accepts | 606 | 0 |
| R4_no_think_literal | 606 | 0 |
| R5_one_target_per_state | 574 | 32 |

Kept rows whose shown answer (the harness's canonical render) differs from the raw answer text: 49.

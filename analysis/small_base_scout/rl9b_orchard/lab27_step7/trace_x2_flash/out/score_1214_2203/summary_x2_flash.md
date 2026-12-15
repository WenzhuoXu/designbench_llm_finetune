# x2 Flash batch: counts (2026-12-14 22:06:07)

States in the list: 612 (orders 7237-7848); by phase {'improve': 146, 'repair': 466}

Units: 1224 finished of 1224 (C files 1224); ended by {'calls': 1188, 'done': 36}; decisions 7355 (mean 6.01 a unit), counted calls 7344
Unit wall clock: first start 2026-12-14 13:30:07, last end 2026-12-14 16:02:59 (153 min)

Replies in the units: 7355; outcome kinds {'solve': 7222, 'refused': 17, 'divergence': 95, 'malformed': 10, 'revisit': 11}
- rationale over the think budget (9B tokens of reasoning + close > 8,000; never a row): 1407 (19.1%)
- answer over 1,024 tokens: 0; finish_reason {'stop': 7354, 'length': 1}; forced close 0
- reasoning not returned as open text: 0; DeepSeek special-token text: 0
- provider answered {'DeepInfra': 7355}; model answered {'deepseek/deepseek-v4.1-flash-1017': 7355}
- think 9B tokens p50 3434 p90 10307 max 35237; API latency s p50 26.311 p90 76.333; solve wall s p50 14.6782 p90 96.3911 mean 36.8 (7317 solves)

| ledger part | API answers with usage | USD | prompt tokens | completion tokens | of which reasoning | cached prompt tokens |
|---|---|---|---|---|---|---|
| pilot | 24 | 0.0728 | 282322 | 157299 | 153853 | 11520 |
| dry units | 24 | 0.0261 | 372613 | 71095 | 67877 | 329088 |
| batch | 7355 | 11.0181 | 82324103 | 32011309 | 30944445 | 67967360 |
| all | 7403 | 11.1171 | 82979038 | 32239703 | 31166175 | 68307968 |

Batch API calls from 2026-12-14T13:30:10 to 2026-12-14T16:02:28
pass 789239r0_trace118.wec.local.cmu.edu_2478882: spent 11.1171 (key 11.1139), cap_closed False, halt None, units_left 0, elapsed 9171 s

## Yield (t1c_yield.py)

| circuit | phase | states | scored | both rule | expectation (1/15) | either sample |
|---|---|---|---|---|---|---|
| Alfio_RAFFC | improve | 5 | 5 | 2 | 0.33 | 3 |
| Alfio_RAFFC | repair | 63 | 63 | 8 | 4.20 | 41 |
| HoiLee_AFFC | improve | 14 | 14 | 5 | 0.93 | 7 |
| HoiLee_AFFC | repair | 54 | 54 | 2 | 3.60 | 25 |
| Leung_DFCFC1 | improve | 4 | 4 | 1 | 0.27 | 3 |
| Leung_DFCFC1 | repair | 64 | 64 | 9 | 4.27 | 38 |
| Leung_DFCFC2 | improve | 52 | 52 | 13 | 3.47 | 29 |
| Leung_DFCFC2 | repair | 16 | 16 | 5 | 1.07 | 8 |
| Leung_NMCF | improve | 19 | 19 | 3 | 1.27 | 11 |
| Leung_NMCF | repair | 49 | 49 | 14 | 3.27 | 33 |
| Leung_NMCNR | repair | 68 | 68 | 5 | 4.53 | 26 |
| Qu2017_AZC | repair | 68 | 68 | 20 | 4.53 | 49 |
| Ramos_PFC | improve | 52 | 52 | 9 | 3.47 | 17 |
| Ramos_PFC | repair | 16 | 16 | 3 | 1.07 | 8 |
| Yan_AZ | repair | 68 | 68 | 14 | 4.53 | 37 |
| all | repair | 466 | 466 | 80 | 31.07 | 265 |
| all | improve | 146 | 146 | 33 | 9.73 | 70 |
| all | both | 612 | 612 | 113 | 40.80 | 335 |

27B on the previous batch (drc xscore 1214_1017): 176 states scored, 22 both-rule (expectation 11.73), 81 either; 267 replies -> 124 on the parent path -> 97 not force-closed -> 91 rows.

## Screen (build_rows_t1c.py report.md)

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

drops.jsonl: {'P_parent_path': 652, 'A5_9b_lengths': 103, 'kept': 574, 'R5_one_target_per_state': 32}

Rows: 574; teacher_model {'deepseek/deepseek-v4.1-flash-1017@DeepInfra (OpenRouter)': 574}; rows holding a fullwidth bar anywhere in their messages: 0; source {'lab27_g27_both_path': 574}
Rows file: /trace/scratch/biosimmlab/wxu2/dopt/flash_x2/score_1214_2203/t1c/rows_t1c.jsonl  sha1 936081fba9afefa3c5c2e22169c791fac20ae24c  bytes 75483187
States incomplete at scoring (a unit missing): 0; continuation errors: 0

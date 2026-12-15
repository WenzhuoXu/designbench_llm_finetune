# T1pub batch after order 7236: stronger-model units from DeepSeek V4.1 Flash (trace, 12-14)

Collection only; nothing was trained. Sources: trace `/trace/scratch/biosimmlab/wxu2/dopt/flash_x2` (`W` below),
its `LOG.txt`, `ledger.tsv`, `dry/`, and the score directory named in section 1.

## 1. Headline

| item | value | source |
|---|---|---|
| states in the batch | 612 (orders 7237-7848; 466 repair, 146 improve; 9 circuits) | `x2/states_x2.jsonl` |
| stronger-model units collected | 1,224 of 1,224 (2 per state), 7,355 decisions, 0 failed | `run/done`, `LOG.txt` |
| own-model units used | 1,836 of 1,836 (drc, `gdrive:dopt_backup/lab27/drc_t1c`), complete on Drive at 22:03 | `logs/cs3_pull.log` |
| states scored | 612, none incomplete, 0 continuation errors | `score_1214_2203/summary.json` |
| both-rule states | 113 (chance expectation 40.80); either sample wins in 335 | `yield.md` |
| rows that pass the screen | **574** (389 repair, 185 improve), 9,088,522 tokens | `t1c/report.md` |
| replies dropped for rationale length | 103 of the 709 parent-path replies (step A5); 1,407 of all 7,355 replies (19.1%) exceeded 8,000 think tokens | `t1c/drops.jsonl`, unit files |
| usage | batch 11.0181 USD, 82,324,103 tokens in, 32,011,309 out; with the checks 11.1171 USD, 82,979,038 in, 32,239,703 out | `ledger.tsv` |
| wall time | collection 153 min (13:30-16:03); scoring and rows 3 min (22:03-22:06) | `LOG.txt` |
| binding resource | collection: the 32 solve slots on 48 cores, 92% occupied (7,317 solves x 36.8 s mean over 32 x 9,171 slot-seconds); delivery: drc's own-model units, complete 6 h after the stronger-model units | unit files, `LOG.txt` |
| rows file | trace `/trace/scratch/biosimmlab/wxu2/dopt/flash_x2/score_1214_2203/t1c/rows_t1c.jsonl`; Drive `gdrive:dopt_backup/lab27/x2_flash/score_1214_2203/t1c/rows_t1c.jsonl`; 75,483,187 bytes | |
| rows file sha1 | `936081fba9afefa3c5c2e22169c791fac20ae24c` on trace (`sha1sum`) and on Drive (`rclone sha1sum`) | |

Yield beside the 27B's. The two models were not run on the same states: the 27B figures are the previous batch
(states up to order 7236, drc score 1214_1017), the Flash figures this batch.

| | states scored | both-rule states | chance expectation | either sample | both-rule replies | on the parent path | not force-closed | after the length step | rows |
|---|---|---|---|---|---|---|---|---|---|
| 27B, previous batch | 176 | 22 (12.5%) | 11.73 | 81 (46.0%) | 267 | 124 | 97 | not on the handover page | 91 (0.52 a state) |
| Flash, this batch | 612 | 113 (18.5%) | 40.80 | 335 (54.7%) | 1,361 | 709 | 709 | 606 | 574 (0.94 a state) |

Rows per circuit and phase (`t1c/report.md`):

| circuit | phase | states | both rule | either | rows |
|---|---|---|---|---|---|
| Alfio_RAFFC | improve | 5 | 2 | 3 | 12 |
| Alfio_RAFFC | repair | 63 | 8 | 41 | 34 |
| HoiLee_AFFC | improve | 14 | 5 | 7 | 24 |
| HoiLee_AFFC | repair | 54 | 2 | 25 | 13 |
| Leung_DFCFC1 | improve | 4 | 1 | 3 | 5 |
| Leung_DFCFC1 | repair | 64 | 9 | 38 | 48 |
| Leung_DFCFC2 | improve | 52 | 13 | 29 | 76 |
| Leung_DFCFC2 | repair | 16 | 5 | 8 | 32 |
| Leung_NMCF | improve | 19 | 3 | 11 | 16 |
| Leung_NMCF | repair | 49 | 14 | 33 | 95 |
| Leung_NMCNR | repair | 68 | 5 | 26 | 22 |
| Qu2017_AZC | repair | 68 | 20 | 49 | 72 |
| Ramos_PFC | improve | 52 | 9 | 17 | 52 |
| Ramos_PFC | repair | 16 | 3 | 8 | 19 |
| Yan_AZ | repair | 68 | 14 | 37 | 54 |
| all | repair | 466 | 80 | 265 | 389 |
| all | improve | 146 | 33 | 70 | 185 |
| all | | 612 | 113 | 335 | 574 |

Screen, rows after each step (`t1c/report.md`): S 1,361 -> P 709 (652 not on the parent path) -> E1, E2, E3, A1, A2, A3,
A4 709 (0 dropped each) -> A5 606 (103) -> E4, E5, H, R1, R2, R3, R4 606 (0 each) -> R5 574 (32, all "same prompt as an
earlier T1pub row with a different target", i.e. the two samples of one state at a shared prompt; 0 against the 9,120
step-7 rows `rows_s7.jsonl`, sha1 f803116e, which were the R5 reference). No reply in the batch exceeded the answer cap,
so the 103 drops at A5 are rationale length. 49 kept rows carry the harness's canonical render of the answer where it
differs from the raw answer text (the builder's existing behaviour). All 574 rows: `teacher_model`
`deepseek/deepseek-v4.1-flash-1017@DeepInfra (OpenRouter)`; none holds a fullwidth bar anywhere in its messages.

## 2. The unit

The 27B unit (`lab27_collect_t1c.py`, md5 d126e8b4) with one change: the reply at each decision comes from OpenRouter.

| item | value | source |
|---|---|---|
| model requested | `deepseek/deepseek-v4.1-flash-1017` | `v1/fx_collect.py` PARAMS |
| provider | order `["deepinfra/fp8"]`, `allow_fallbacks` false, `require_parameters` true, `transforms` [] | same |
| sampling | temperature 1.0, top_p 1.0, max_tokens 32768, no seed, no tools | same (the cold-start teacher's request) |
| reasoning effort | high | pilot, section 4 |
| samples per state | 2 | unchanged |
| continuation length | 6 counted simulator calls / 12 decisions | unchanged |
| state prompt, harness, simulator | the drc harness copy at `W/harness/repo` (aggregate md5 of its source files equal on drc and trace) | section 4 |
| request identity | default urllib client; no referer, title, user, project or email fields | `v1/fx_collect.py` `post_json` |
| recorded in every reply | `api.provider`, `api.model` (as answered), `api.requested_model`, response id, `usage` with cost, the raw response | unit files |

Unit files keep the scorer's slot name: `T1pub_<order>__g27_<j>.jsonl` with `j` in {0, 1}. The scorer and the row builder
read that name, so they run unchanged; the rows' `source` field therefore still reads `lab27_g27_both_path`. The teacher
is identified by `teacher_model` (`deepseek/deepseek-v4.1-flash-1017@DeepInfra (OpenRouter)`), `teacher_provider` and
`teacher_request_model`, written by a copy of the scorer (`v1/lab27_score_flash.py`, md5 06394dda; diff of 3 fields
against `lab27_score.py` a660120a in `code/v1/lab27_score_flash.diff`). The installed scorer was not edited.

One draw per decision and no redraws, as in the 27B unit. A reply over the think budget still plays in its unit
(the continuation is the model's own) and is removed from the rows at screen step A5.

### Model id (read 12-14 after the batch)

OpenRouter released the snapshot `deepseek/deepseek-v4.1-flash-1214` on 12-14 and the unpinned ids now carry its price
(coordinator's reading of the models page). This batch stayed on the pinned 1017 snapshot throughout:

| where | value | count |
|---|---|---|
| id sent, `v1/fx_collect.py` line 67 | `deepseek/deepseek-v4.1-flash-1017` (no unpinned id, alias, `:batch` or `:tee`) | constant |
| `api.requested_model` in the batch's units | `deepseek/deepseek-v4.1-flash-1017` | 7,355 of 7,355 |
| `api.model` as the API answered, in the units | `deepseek/deepseek-v4.1-flash-1017` | 7,355 of 7,355 |
| model and provider columns of `ledger.tsv` (checks included) | `deepseek/deepseek-v4.1-flash-1017`, DeepInfra | 7,403 of 7,403 |
| cold-start collection of 12-04 (`~/dopt/runs/flash9b/flash9b_episodes.tar.gz`), `model` fields in its episode files | `deepseek/deepseek-v4.1-flash-1017`; `actor_id` `deepseek/deepseek-v4.1-flash-1017@deepinfra/fp8`; provider DeepInfra | 65,515 `model` fields, no other value |
| Flash ids in the trace harness code (`~/dopt/repo/harness`) | `deepseek/deepseek-v4.1-flash-1017` only | 3 occurrences |

The batch did not reuse the flash9b loop. Its cost ledger (`cost_ledger.tsv`) has no model column; the id above is
read from the episode files.

## 3. Row format

The row target is the one the cold-start rows carry for Flash's reasoning:
`completion = reasoning.strip() + "\n</think>\n\n" + answer + "<|im_end|>"`, prompt rendered by the 9B template ending
`<|im_start|>assistant\n<think>\n`. Read on the dry units' rows: completion equals that string exactly.

Rules applied before a reply can become a row:

| rule | where | effect |
|---|---|---|
| only reasoning returned as open text (`reasoning.text` blocks) | collector | any other block type empties the reasoning (`api.reasoning_withheld`); screen step E3 drops the row |
| DeepSeek special-token text (fullwidth bar U+FF5C) in reasoning or answer | collector | reasoning emptied (`api.provider_artefact`); E3 drops the row. 1 of 18,532 stored flash9b draws carried it |
| rationale longer than 8,000 tokens (9B tokenizer, reasoning + close) | screen step A5 | row dropped, never truncated |
| model name in reasoning or answer (`deep\s*-?\s*seek`) | screen step A4 | row dropped |
| text that the prompt cannot answer | screen steps P, E1-E5, H, R1-R5 unchanged | as for the 27B rows |

Format check (job 789238): the dry units' 12 winning-sample rows with the own-model score forced below the stronger
model's, so that every screen step runs; this output is marked `screen_check_only` and is not data.
12 -> P 6 -> E1, E2, E3, A1-A4 6 -> A5 5 (one rationale of 9,245 tokens) -> E4, E5, H, R1-R5 5.
No kept row had a shown answer different from the raw answer.

## 4. Checks before the batch (job 789227, 8 cores, 11:04-11:16)

| check | result |
|---|---|
| trace simulator against drc's stored results | 3 stored decisions of `T1pub_Leung_NMCF__lab27s4_qwen35_9b__s1` re-solved on trace: 0 mismatches |
| harness copy | aggregate md5 over source files and over `families/t1pub_analog` equal on drc and trace (163 files each) |
| effort, by the cold-start rule (highest level with at least 90% of first draws fitting the think budget and answer cap) | first 12 states of the previous batch: high 12/12 fit (think tokens p50 1,613, max 7,008); max 5/12 fit (p50 10,554, max 29,540) -> high |
| reasoning visibility | every reasoning block of type `reasoning.text`; provider answered DeepInfra; model answered `deepseek/deepseek-v4.1-flash-1017` |
| full units on 2 previous-batch states (7000 improve, 7002 repair) | 4 units, 24 decisions, all solved, all finish `stop`; 3 of 24 rationales over 8,000 tokens |
| scorer and builder on those units with their own-model units from Drive | accepted; 2 states scored, one winning sample each, no both-rule state |
| cost of the checks | 48 API answers, 0.0990 USD, 654,935 tokens in, 228,394 out (ledger; key-side usage rose by 0.0990) |

## 5. Money

Key usage before the first call: 79.2689 USD of a key limit of 100 (`keyinfo.py`, 12-14). Cap for this task: 20 USD of
new usage, enforced by the collector from the ledger and from the key's own usage figure, whichever is larger, with a
per-call reservation and state admission by projected cost. The account's credit went from 80 to 130 USD during the
checks (`credits.py`); the key limit of 100 is the binding money limit.

| ledger part | API answers | USD | tokens in | tokens out | of which reasoning | cached tokens in |
|---|---|---|---|---|---|---|
| effort pilot | 24 | 0.0728 | 282,322 | 157,299 | 153,853 | 11,520 |
| check units | 24 | 0.0261 | 372,613 | 71,095 | 67,877 | 329,088 |
| batch | 7,355 | 11.0181 | 82,324,103 | 32,011,309 | 30,944,445 | 67,967,360 |
| all | 7,403 | 11.1171 | 82,979,038 | 32,239,703 | 31,166,175 | 68,307,968 |

Key-side usage rose by 11.1139 USD over the same calls (collector's end-of-pass record). `credits.py` at 22:10:
total_usage 90.3859 of total_credits 130, a rise of 11.1171 since before the first call; by subtraction 9.61 USD remain
under the key limit of 100. The cap was not reached;
no HTTP 402 and no rate-limit answer occurred (0 error lines in `logs/collect_789239.log`).

## 5b. Collection (job 789239, trace `cpuonly`, 48 cores, 13:29:48-16:03:28)

| item | value |
|---|---|
| state list | `gdrive:dopt_backup/lab27/x2/states_x2.jsonl`, first seen on Drive at 13:27 (absent at 13:07); 612 states, orders 7237-7848 (466 repair, 146 improve), 18 episode logs; md5 acaeab88 as in `MD5SUMS_t1c5`; pool3 `pool.jsonl` md5 792df82c as listed |
| units | 1,224 of 1,224 finished, 0 failed; 1,188 ended at 6 counted calls, 36 by the model's own end |
| decisions | 7,355 (6.01 a unit); 7,344 counted simulator calls |
| outcome kinds | solve 7,222, divergence 95, refused 17, malformed 10, revisit 11 |
| finish reason | `stop` 7,354, `length` 1; forced close 0 |
| provider and model as answered | DeepInfra 7,355; `deepseek/deepseek-v4.1-flash-1017` 7,355 |
| reasoning not returned as open text / special-token text | 0 / 0 |
| rationale over 8,000 tokens (never a row) | 1,407 replies (19.1%); think tokens p50 3,434, p90 10,307, max 35,237 |
| answer over 1,024 tokens | 0 |
| API latency | p50 26.3 s, p90 76.3 s |
| solve wall time | p50 14.7 s, p90 96.4 s, mean 36.8 s (7,317 solves) |
| wall time | 153 min from first call to last unit (13:30:07-16:02:59) at 64 units in flight and 32 solve slots |
| Drive copy | `gdrive:dopt_backup/lab27/x2_flash/{C,done}`: 1,224 + 1,224 files, 808,981,517 bytes in C, `gbk.sh` check=ok; `ledger.tsv` beside them |

## 6. Files created on clusters

trace, all under `/trace/scratch/biosimmlab/wxu2/dopt/flash_x2` (3.8 GB in total with the files that were there before):

| path | content |
|---|---|
| `v1/` | `make_collect.py`, `fx_collect.py` (md5 18815edc), `fx_collect.diff`, `lab27_score_flash.py` (06394dda), `lab27_score_flash.diff`, `fx_pilot.py`, `fx_env.sh`, `fx_summary.py`, `peek_dry.py`, `job_dry.sh`, `job_screencheck.sh`, `job_collect.sh`, `job_score.sh` (copies in `code/` here) |
| `ledger.tsv`, `GO_BATCH`, `LOG.txt`, `logs/` | usage ledger (7,403 lines), the effort level, the job log, per-job logs |
| `dry/` | pilot draws, the 4 check units, their score and `screen_check/` (marked `screen_check_only`; not data) |
| `x2/` | copy of `gdrive:dopt_backup/lab27/x2` (state list, pool3) |
| `run/` | `C/` 1,224 unit files, `done/` 1,224 metas, `runs/`, `claims/`, the end-of-pass record |
| `cs3/` | copy of the batch's 1,836 own-model units and metas from Drive, two name lists |
| `other/rows_s7.jsonl` | copy of the step-7 rows from Drive (R5 reference, 1.5 GB) |
| `score_1214_2203/` | scorer and builder outputs, `summary_x2_flash.md`, `SHA1SUMS`, `MD5SUMS_code` (small files copied to `out/` here) |

Also on trace: job directories `/trace/group/biosimmlab/wxu2/.slurm-mcp/jobs/{j3640,j3641,j3642,j3662,j3668}`
(slurm 789227 checks, 789238 format check, 789239 collection, 789360 cancelled before it started, 789431 scoring).

Drive: `gdrive:dopt_backup/lab27/x2_flash/C` (1,224 files), `done` (1,224), `ledger.tsv`, `score_1214_2203` (21 files,
828,992,901 bytes), each copied by `gbk.sh` with check=ok. `x2_flash/from_drc/` was there before this work.

drc and Orchard: nothing created, nothing changed. Files in `flash_x2/` that were there before (`flash_collect_t1c.py`,
`make_score_flash.py`, `peek_prev.py`, the scorer, reward, yield and builder copies, `harness/`, `in/`, `prev/`) were
read and run, not edited.

## 7. What did not go as written

- The batch holds 612 states, not the roughly 310 the handover page expected (`draw_x2.json`: 612 rest states).
- The checks before the batch cost 0.099 USD; the brief allowed a few cents.
- The collector is the draft `flash_collect_t1c.py` (md5 6ae899f9) that was already in `flash_x2/` and had made no API
  call, with five asserted changes applied by `v1/make_collect.py` (effort argument, the two reasoning rules of
  section 3, the cap-stop flag, the header); the diff is `code/v1/fx_collect.diff`.
- Units and rows keep the 27B's slot and labels: unit files `__g27_<j>`, rows `source` = `lab27_g27_both_path`,
  `lab27_round` = `t1c`. The model is named only in `teacher_model`, `teacher_provider`, `teacher_request_model` and
  in each reply's `api` block.
- The pilot's first draws all fit the think budget (12 of 12); across the batch 19.1% of replies did not. Effort
  stayed at the level the rule chose; the cost was 103 rows at A5.
- One reply of 7,355 ended with finish reason `length`.
- trace `cpuonly` (qos normal) ran both jobs. The collection job waited 2 h 11 min in the queue, and started at 13:30;
  the state list was first seen on Drive at 13:27. The 24-core `cpuonly-debug` allowance was in use by other jobs
  of the same account from 12:37; a second copy of the collection job queued there was cancelled before it started.
- The scoring job waited inside the job for the own-model units from 17:55 to 22:03 on 4 cores.
- The branch was pushed with the WenzhuoXu `gh` login for that one command; the active `gh` account on the PC is a
  different one and was left as it is.

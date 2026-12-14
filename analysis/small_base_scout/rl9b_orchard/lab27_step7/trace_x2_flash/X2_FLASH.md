# T1pub batch after order 7236: stronger-model units from DeepSeek V4.1 Flash (trace, 12-14)

Collection only; nothing was trained. Sources: trace `/trace/scratch/biosimmlab/wxu2/dopt/flash_x2` (`W` below),
its `LOG.txt`, `ledger.tsv`, `dry/`, and the score directory named in section 1.

## 1. Headline

BATCH_PENDING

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

Key-side usage rose by 11.1139 USD over the same calls (collector's end-of-pass record). The cap was not reached;
no HTTP 402 and no rate-limit answer occurred (0 error lines in `logs/collect_789239.log`).

## 5b. Collection (job 789239, trace `cpuonly`, 48 cores, 13:29:48-16:03:28)

| item | value |
|---|---|
| state list | `gdrive:dopt_backup/lab27/x2/states_x2.jsonl`, on Drive at 13:27; 612 states, orders 7237-7848 (466 repair, 146 improve), 18 episode logs; md5 acaeab88 as in `MD5SUMS_t1c5`; pool3 `pool.jsonl` md5 792df82c as listed |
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

FILES_PENDING

## 7. What did not go as written

DEVIATIONS_PENDING

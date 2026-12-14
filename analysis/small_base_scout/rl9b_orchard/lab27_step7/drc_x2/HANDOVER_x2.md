# T1pub batch beyond order 7236 (x2): handover for the stronger-model units

Written 12-14 ~11:00 for the session that collects the stronger-model units through the API. The coordinator's order
(12-14 10:5x) changed this batch so that drc runs no 27B units. drc keeps three things: the state list, the own-model
(step-4 adapter) units, and this page. Step 7 (Orchard stages 93-95 and drc's block 7160-7179) is a separate thing and
reads none of these files.

## 1. What exists, where, when

| item | where (drc unless stated) | state at 11:00 |
|---|---|---|
| source episodes | `/home/wxu/dopt_9b/t1pub/meas_s4train_s34/runs/sft/episodes_T1pub/lab27s4_qwen35_9b/*__s[34].jsonl` | The step-4 model plays seeds 3-4 on the 9 T1pub train circuits: 18 episodes, started 10:41 on GPU 4, expected end ~13:15-13:30. |
| prefix pool | `/home/wxu/dopt_9b/t1pub/coll/pool3/` (`pool.jsonl`, `pool_report.json`, `episodes/`) | Built after the episodes end (~36 min). |
| state list | `/home/wxu/dopt_9b/t1pub/coll/states_x2.jsonl` | Drawn after pool3, expected ~14:05-14:15. Expected size ~310 states (pool2 gave 625 eligible prefixes from 18 episodes). The exact count is in the `[t1c chain5b] list states_x2.jsonl:` line of `coll/LOG.txt` and in `MD5SUMS_t1c5`. |
| own-model units | `/home/wxu/dopt_9b/t1pub/coll/run/C/T1pub_<order>__cs3_{1,2,3}.jsonl` (+ `run/done/`) | One run over the whole list (3 units per state). Expected end ~21:00-22:00 tonight, at drc's rate of 60 units per 26-36 min. |
| driver | `coll/t1c_chain5b.sh` (md5 45603c44, pid 3226784, log tag `[t1c chain5b]`) | Waits for the episode run. GPU 4 is released when the own-model run ends. |

**Why the source episodes are new.** The 237's source is pool2: 706 prefixes from the step-4 model's seed-1/2 episodes on
the same 9 circuits. It has no eligible prefix left:
- 384 entries are in the 375;
- 241 are in the 237;
- 72 have fewer than 6 calls left;
- 9 are initial states.

Seed 0 is not drawn from, as in rounds 4-5. The new batch uses the same model, harness, circuits and settings as j3543;
only the seeds differ.

**Selection rule** (`coll/s6/drest/t1c_draw_rest.py`, the 237's rule). It takes pool entries that meet all of these:
- source "base";
- family T1pub;
- at least 6 calls left;
- not in the render-check exclusions (`coll/excl_render2_pool3.jsonl`);
- the first entry per (episode, calls).

Every remaining entry is taken. The order is round-robin with `random.Random(0)`. Orders start at 7237 and rounds at 127.

**State record fields:**
- `sid` (`T1pub_<order>`), `order`, `round`, `prefix_id`, `problem_id`, `family`/`family_id` (T1pub), `group_id`;
- `log` (path relative to the pool dir, e.g. `episodes/T1pub_X__lab27s4_qwen35_9b__s3.jsonl`), `upto` (decision index of the state);
- `calls`, `remaining`, `phase` (repair or improve), `stratum`, `k_used`, `prompt_len`;
- `s_P` null (the scorer sets it), `hzn1` null (so every state gets 3 fresh step-4 units).

## 2. Unit and claim layout (`coll/lab27_collect_t1c.py`, md5 d126e8b4)

**Unit:** `(state, role, sample)`, named `<sid>__<role>_<j>`.

| role | samples | seeds | model |
|---|---|---|---|
| `g27` | j = 0, 1 | 1000 + j | 27B |
| `cs3` | j = 1, 2, 3 | 2000 + j | step-4 adapter on Qwen3.5-9B |

The scorer's step-4 sample 0 is the state's own stored episode continuation, read from the pool episode itself.

**Run dir** (`coll/run` on drc):

| path | what it is |
|---|---|
| `claims/<unit>` | Created with O_EXCL. Holds JSON `{job, restart, host, pid, tag, t}`, touched every 240 s and after every decision. |
| `runs/<unit>.meta` | Unit metadata, written at unit start. |
| `runs/<unit>.<tag>.partial` | Checkpoint rewritten after every decision. A later attempt resumes the longest one. |
| `runs/<unit>.<tag>.jsonl` | The finished log, hard-linked to `C/<unit>.jsonl` (first finisher wins). |
| `done/<unit>.json` | Final meta (see below). |

A claim counts as stale when any of these holds:
- its mtime is older than 1,200 s;
- its slurm job is gone;
- its job restarted.

A stale claim is renamed `<unit>.dead.<tag>` and its unit taken over. A unit is done when `done/<unit>.json` exists.

**done meta fields:**
- `sid`, `role`, `sample`, `seed`, `src`, `src_upto`, `start_calls`, `start_decisions`;
- `B`, `k_calls` 6, `k_dec_max` 12, `episode_id`, `prefix_id`, `problem_id`, `family_id`, `remaining0`, `s_P`;
- `sampling`, `template_kwargs`, `tokenizer`, `started`, `end`;
- `why` (one of `done`, `calls`, `decisions`, `overflow`), `n_dec`, `end_calls`, `calls_made`, `done`, `attempt`, `attempt_end`.

**C file** = an `Episode.write` log (dopt format v2):
- record 0 is the header: `problem`, `think_budget_tokens` (8000 on T1pub), `episode_id`, `branch`, `actor`, `harness`, `context_cfg`, ...
- then one `decision` record per reply: `t`, `reply`, `shown`, `parsed`, `outcome` (`kind`, `node`, `parent`, `action_text`, `call`), `node` (design + simulator result), `incumbent`, `context` (`hash`, `k_used`, `prompt_len`), `actor`, `remaining`, `verdicts`, ...
- `reply` holds: `reasoning`, `answer`, `think_end`, `think_tokens`, `think_budget`, `forced_close`, `finish_reason`, `prompt_tokens`, `answer_tokens`, `model`, `seed`, `latency_s`, `ids_method`, `usage`, `server`, `error`.

The scorer finds a 27B unit as `C/<sid>__g27_<j>.jsonl` in any run dir passed to `--runs`. It finds a step-4 unit as `C/<sid>__cs3_<k>.jsonl`.

## 3. How a 27B unit was run (`t1c_drc.sh` ROLE=g27 + `lab27_collect_t1c.py --role g27`)

**Server** (vLLM on 127.0.0.1, GPU 4, TP 1):
- Qwen3.8-27B base, revision 1d4bf0f2, weights `/storage/wxu/lab27/m27`, served name `base`;
- bf16, `max-model-len` 131072, utilisation .80, 24 sequences, prefix caching.

**Client:** `--role g27 --tokenizer m27 --ref-tokenizer <9B dir> --conc 24 --solve-slots 6 --actor-id Qwen/Qwen3.8-27B@1d4bf0f2`.

**Restore.** `Episode.from_log(pool log, upto, resolve=False, branch=True)`. There is no simulator re-run for the prefix; the branch gets a fresh episode id.

**Window.** The unit stops at the first of:
- 6 counted simulator calls from the state;
- 12 decisions;
- episode end;
- context overflow.

**Prompt per decision.** `fit_messages(ep, ...)` builds the messages: the student's harness, k_recent 3, answer cap 1024. The 27B gets `shown_view(msgs)`: a past assistant turn holding `</think>` is cut to the text after its last `</think>`, with leading newlines stripped. That is what the 9B template shows. This view is rendered with the 27B's chat template plus `reasoning_effort: "medium"`. At start the client checks that this rendered text equals the 9B render of the unchanged messages with `preserve_thinking: False`, and aborts if it differs. The context record stored for the decision is that of the unchanged messages; the screen's H and R1 steps compare against it.

**Sampling:**
- T 0.6, top-p 0.95, top-k 20, min-p 0, presence 0;
- per-decision seed = `crc32("<episode_id>|<len(records)>|<actor seed>") & 0x7fffffff`;
- the answer call uses seed + 1.

**Think budget and forced close** (`dopt/llm.py` `LLMActor.reply`):
1. **Think.** `/v1/completions` from the prompt token ids, `max_tokens` = think budget (8000 on T1pub, from the problem record), stop at the `</think>` id.
2. **Close.** If the sample closed its thinking itself, `</think>` is appended. Otherwise (budget reached, or `<|im_end|>`) the forced close ids of `"\n</think>\n\n"` are appended. These ids are not sampled, and the reply is marked `forced_close: true`.
3. **Answer.** `/v1/completions` continued from prompt + think + close ids, never retokenised text. Up to 1024 tokens, stop at `<|im_end|>`.
4. **Overflow.** If prompt + budget + close + 1024 > 131072, the unit ends with `overflow`.

**Simulation.** The reply goes through `ep.step_reply`: parse, action, then the T1pub simulator (ngspice). Solves run under a semaphore of solve slots and are CPU-bound. Every decision is checkpointed.

**Step-4 role for comparison:**
- Qwen3.5-9B with the vLLM LoRA `lab27s4/final` (`/home/wxu/dopt_9b/lab27s4/final`, sha1 28206962e467) under the model name `base`;
- T 1.0, top-p .95, top-k 20, presence 1.5;
- the student's own template.

## 4. How step 6/7 scores a state and builds rows

Run on Orchard in `lab27s7_train.sh`, and on drc in `coll/s6/xscore/xscore.sh`. The working directory is the harness with T1pub: drc `/home/wxu/dopt_9b/t1pub/repo`, Orchard `lab27/t1c/harness_t1c`. Use `PYTHONPATH=<harness>:<dir holding lab27_score.py and lab27_reward.py>` and the T1pub solver env (`coll/t1c_env.sh` on drc).

```
python t1c_yield.py prep STATES /home/wxu/dopt_9b/t1pub/data/ord_0942/train.jsonl 0 SC/states_score.jsonl
python lab27_score.py --states SC/states_score.jsonl --pool <pool dir> --runs RUN1,RUN2 --tokenizer <9B dir> --out SC --workers N
python t1c_yield.py yield SC/states_score.jsonl SC/states_scored.jsonl > SC/yield.md
python build_rows_t1c.py --score SC --states SC/states_score.jsonl --out ROWS/t1c --tokenizer <9B dir> \
    --other-rows <rows already in training> --p-rule held
```

**File versions.** All four files have the same md5 on drc and Orchard:

| file | md5 | drc path |
|---|---|---|
| `lab27_score.py` | a660120a | `/storage/wxu/lab27` |
| `lab27_reward.py` | 937b3b67 | `/storage/wxu/lab27` |
| `t1c_yield.py` | b2ce846f | `coll` |
| `build_rows_t1c.py` | e663c54d | `coll/s6up2` |

The problem file for `s_P` is the 09:42 train file (md5 09e6aa46). On drc that is `t1pub/data/ord_0942/train.jsonl`, not `coll/data/train.jsonl`.

**`t1c_yield.py prep`.** Sets `s_P = 2|better − ordinary|` per circuit from that file.

**`lab27_score.py`:**
- **Inputs.** A state counts when both 27B samples (j 0, 1) and four step-4 samples are present: the stored continuation from the pool episode plus cs3 1-3.
- **Replay.** Each continuation is cut at the same window and replayed without solves.
- **Reward per decision.** `r_raw = lab27_reward.call_reward(held state before, after, kind, direction, s_P, "improve", cell "T1pub|improve")`. A repair state's held state is min V over the held designs.
- **Totals.** U = Σ r_raw.
- **Win.** A 27B continuation's U is strictly above every step-4 sibling's U.
- **Outputs:** `continuations.jsonl`, `states_scored.jsonl`, `replies_g27.jsonl`, `replies_cs3.jsonl`, `rows_g27_win.jsonl`, `summary.md`/`summary.json`.
- **Rows** (`rows_g27_win.jsonl`). One row per decision of each winning 27B continuation:
  - `messages` = `build_messages` at that decision + `{"role":"assistant","reasoning_content": reasoning,"content": shown}`;
  - `prompt_ids` = 9B render with `preserve_thinking False`;
  - `completion_ids` = 9B tokens of `reasoning + "\n</think>\n\n" + shown + "<|im_end|>"`;
  - `mask` all 1;
  - `teacher_model` is a fixed string `"Qwen/Qwen3.8-27B@1d4bf0f2"` in the code.

**`t1c_yield.py yield`.** Counts both-rule states (both 27B continuations win) per circuit and phase, against the no-difference expectation of 1/15 per state.

**Step 7's weighting.** `rows_s7.jsonl` = `rows_s6.jsonl` + 4 × `rows_t1c.jsonl`. Init is cs3 (run3/final).

## 5. The screen (`build_rows_t1c.py`, steps in order; a row failing one is dropped and counted in `drops.jsonl`)

| step | keeps a row when |
|---|---|
| S | its state is both-rule |
| P | the decision is on the parent path to the continuation's end incumbent. `--p-rule held`: a repair continuation with no feasible design at its end follows the path to the first node attaining min V. |
| E1 | outcome kind is `solve`, `divergence` or `archive` |
| E2 | the reply was not force-closed |
| E3 | the assistant turn has non-empty reasoning and non-empty shown answer |
| A1 | the answer call's `finish_reason` is `stop` |
| A2 | none of `<think>`, `</think>`, `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` appears in reasoning, answer or shown |
| A3 | no character of these scripts appears (`dopt/accept.py _SCRIPT`): Cyrillic, Hebrew, Arabic, Devanagari, Thai, kana, CJK, Hangul, half-width kana |
| A4 | no match of `deep\s*-?\s*seek` (case-insensitive) in reasoning, answer or shown (`_SELF`) |
| A5 | 9B tokens of `reasoning + "\n</think>"` ≤ the think budget (8000), and of `answer + "<|im_end|>"` ≤ 1024 |
| E4 | prompt + completion ≤ 65,536 tokens |
| E5 | not a duplicate (prompt_ids + completion_ids) |
| H | sha256 of the request messages equals the context hash stored for that decision |
| R1 | the episode restored up to the decision gives the same `build_messages`, hash and 9B `prompt_ids` |
| R2 | reasoning, shown answer and `completion_ids` equal the stored reply |
| R3 | the env accepts the action: parse, parent exists, `env.apply` gives a new design, canonical answer equals shown |
| R4 | no literal `/think` in any assistant turn |
| R5 | one target per prompt: the first row wins, `--other-rows` first; a row identical to an `--other-rows` row is dropped |

**Reference counts.** The interim screen on 176 complete states of the 237 (drc, 10:19) gave:
- 22 both-rule states (expectation 11.73), 81 with either sample winning;
- 267 → 124 (P) → 97 (E2) → 91 rows (R5 within the batch).

## 6. Drive paths (`gdrive:dopt_backup/...`)

| path | content |
|---|---|
| `lab27/x2/` | `states_x2.jsonl`, `draw_x2.json`, `excl_render2_pool3.jsonl`, `MD5SUMS_t1c5`, `pool3/` (incl. `episodes/`, needed to restore states and for the stored step-4 sample). chain5b copies them there once the list is drawn and logs `... on Drive (gdrive:dopt_backup/lab27/x2)`. |
| `lab27/drc_t1c/C`, `lab27/drc_t1c/done` | drc's finished units, the x2 own-model units included. `coll/sync_drc_t1c.sh` (pid 1273345) pushes them every 30 min. It also copies `lab27/orchard_t1c/done` into drc `run/done` (ignore-existing). |
| `lab27/orchard_t1c/C`, `lab27/orchard_t1c/done` | Orchard's units of the 375/237. |
| `drc/home/dopt_9b/t1pub/meas_s4train_s34` | The seed-3/4 source episodes. The episode run's last step copies them here. |
| `orchard/home/lab27s7/keep`, `orchard/home/lab27s7/rows` | Step-7 adapter + reports, and `rows_s7.jsonl` + `t1c/`. Stage 94 writes these when it ends. Step-6 rows are on Orchard at `/project/community/wxu2/dopt_b1_9b/lab27/step6/work/rows/rows_s6.jsonl` (sha1 in `SHA1SUMS`). |

## 7. drc rules that hold for this batch

- vLLM listens on 127.0.0.1 only. GPU 4 is taken under `/home/wxu/dopt_9b/gpu4.lock`.
- Other users' processes are not touched. The owner's training processes on GPUs 0-4 are not touched.
- `coll/run/STOP` stops every client on the run dir (chain5b included).
- No 27B server starts for this batch: chain5 (which had a g27 role) was stopped at 10:42, while it was still waiting, before any server started. Its text is kept in `coll/s7x/t1c_chain5.sh.stopped`.

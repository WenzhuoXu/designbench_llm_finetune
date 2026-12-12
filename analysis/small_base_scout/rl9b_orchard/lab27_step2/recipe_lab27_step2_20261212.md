# lab27 step 2: one supervised round on the simulator-screened 27B rows (recipe, final 12-12 01:30)

Ordered by the coordinator at 12-11 23:10 and amended at 12-12 after the independent reading (`analysis/b27_eval_20261207/attack_lab27_step2_20261212.md`, sections A-F). The amended order replaces the first version in full: screened rows from T4 only, a both-continuations rule, PARENT-path rows, the cs3 acceptance conditions, a context-hash rule, and a T4-only measurement. The coordinator's GO (12-12) set the composition: **all of round 3's rows plus the screened T4 rows of rounds 1 and 2** (section 2).

Method and data only. Stages 72 and 73 are installed on the chain behind stage 71 (12-12 01:26; section 7). Stage 74 is not on the chain; its T4-only draw runs on drc GPU 4 (section 8). Times are Orchard clock.

## 1. Rows from the screened 27B continuations

### 1.1 Source, U, and the screening rule

**Score files.** Round 1 uses lab27 `score_184828`:
- Orchard: `/project/community/wxu2/dopt_b1_9b/lab27/score_184828/`
- Drive: `gdrive:dopt_backup/lab27/score_184828/`

It scored 800 states (400 T3, 400 T4), all complete. Round 2 is scored by stage 72 when round 2 ends, with the same `lab27_score.py` on `run2` / `run2_drc` and `states_lab27_r2.jsonl`.

**What U is.** U uses no reference. It is the sum, over at most 6 counted calls or 12 decisions of a continuation, of stage 64's improve-cell call reward on the raw incumbent (`lab27_score.py:107-111`; `lab27_reward.py:101-140`, byte-identical to `impl_cap4v/dopt_rl/reward.py`). The incumbent only improves, so U telescopes:
- **T4:** ln((C_start + 0.01) / (C_end + 0.01)), with C the incumbent's cost in USD and a one-cent offset.
- **T3** (not used in this step): (mass at the state − mass at the cut) / mass of design #0.

No witness or reference file is read: lab27_score.py never imports `dopt.score`. The rebuilt references change no row and no win. They change the measurement only.

**Family.** T4 only. T3 leaves the screened set; its discrete choices get their own stage later.

**Screening rule.** A T4 state gives rows only when **both** 27B continuations end strictly above every cs3 sibling: U_g27[j] > max(U_cs3) for j = 0 and 1. This is `lab27_score.py`'s own win test, applied to both samples, with a numerical tolerance of 1e-12. The rule has no threshold. With 2 samples against 4 and no difference between the sources, the chance of passing is (2/6)(1/5) = 1/15.

Rounds 1 and 2 use the same rule.

### 1.2 What a row is

**Row unit.** The replies of a passing state's two continuations that lie on the PARENT path to the continuation's end incumbent:
- The end incumbent is the incumbent recorded after the last decision of the 6-call / 12-decision window.
- A path reply is the decision that created the end incumbent, or one that created one of its ancestors inside the window.
- The continuation's other replies are not rows. Those misses stay in the history the kept replies answer, because prompts are unchanged.
- The path is read from the episode logs: each decision record's `outcome.node`, `outcome.parent` and `incumbent`.

**Format.** A row has the cs3 rounds' own format, `dopt/rows.py` (format v2), as written by `lab27_score.py`.
- **Prompt:** `messages = build_messages(episode replayed to decision t, k_used)` with harness 55159df, then `prompt_ids = render_ids(Qwen3.5-9B tokenizer, messages)` with `{"preserve_thinking": false}`.
- **Prompt check:** the request text was dropped from the lab27 logs, but each decision keeps the sha256 of the served messages (`dopt/context.py` context_record). Rule H (1.3) keeps a row only when the rebuilt messages have the same sha256, so the rebuilt prompt is the prompt the 27B was served.
- **Target:** `completion = reasoning.strip() + "\n</think>\n\n" + shown.strip() + "<|im_end|>"`, where `shown` is the harness's canonical answer: the rationale verbatim plus the canonical ACTION and PARENT lines.
- Mask 1.0 on every completion token. `domain` = T4, `phase` = improve.
- Rows keep the thinking, following the owner's rule "rationale before action".
- Extra fields kept for reading: `sid`, `sample`, `j`, `c_abs`, `remaining0`, `kind`, `r_raw`, `margin_U_state`, `lab27_round`.

### 1.3 Exclusions, in this order

| # | drops | rule and source |
|---|---|---|
| E1 | outcome kind not in {solve, divergence, archive} | cs3 row eligibility (`dopt/episode.py` `_record`): refused, malformed, unfinished, revisit, stop |
| E2 | forced close | `dopt/rows.py`: natural closes only |
| E3 | empty reasoning or empty shown answer | no unfinished replies |
| A1 | answer finish_reason not "stop" | `dopt/accept.py:5` |
| A2 | a think tag or Qwen special-token string in the reasoning, the raw answer or the shown answer | accept.py:12-13 (`DEFAULT_SPECIAL`) |
| A3 | language mixing: CJK, kana, Hangul, Cyrillic, Arabic, Hebrew, Thai, Devanagari | accept.py:14 (`_SCRIPT`) |
| A4 | teacher self-naming | accept.py:14-15 (`_SELF`) |
| A5 | 9B-tokenizer length of reasoning + "\n</think>" over the think budget (8,000), or of answer + "<|im_end|>" over the answer cap (1,024) | accept.py:16-18; budget from the log header; cap from `lab27_collect.py:173` |
| E4 | prompt + completion over 65,536 tokens | cs3 rounds' length rule |
| E5 | duplicate: the same `prompt_ids` and `completion_ids`; the first is kept | no duplicate rows |
| H | sha256 of the rebuilt request messages differs from the stored context hash | coordinator rule 5; `rows.py:14` (stored request, never rebuilt) |

The harness's own regexes and special-token list are imported (`dopt.accept`).

"One task per prompt": every row is one decision of one episode.

### 1.4 Counts (round 1)

From the dry run, Orchard job 185390, 12-12 01:17. Report: Orchard `lab27/step2/work/dry_r1b/report.md`. `drops.jsonl` names the step that removed each candidate reply.

**States** (400 T4):
- both-continuations rule: **80**;
- either sample, for information: 202;
- no-difference expectation under the both rule: 400/15 = 26.7.

In all 160 continuations the end incumbent was made inside the window.

**Rows after each step.** Columns are calls left at the state.

| step | 6-10 | 11-20 | 21-30 | 31-39 | all |
|---|---|---|---|---|---|
| replies of the 160 continuations | 110 | 354 | 278 | 244 | 986 |
| after the PARENT-path rule | 61 | 188 | 159 | 162 | 570 |
| after E1 (kind) | 61 | 188 | 159 | 162 | 570 |
| after E2 (forced close) | 58 | 181 | 150 | 158 | 547 |
| after E3, A1-A5, E4, E5 | 58 | 181 | 150 | 158 | 547 |
| after H (context hash) | 58 | 181 | 150 | 158 | **547** |

Drops:
- The path rule removes 416 replies. The 986 replies held solve 917, revisit 30, malformed 21 and refused 18.
- E2 removes 23.
- The acceptance conditions, E4, E5 and H remove nothing.
- **Hash rule: 0 failures.** Every kept row's rebuilt request has the stored sha256.

**Thinking length of the kept rows**, beside cs3 (2,370 tokens per decision on T4, forced close .035):
- 27B token count: quartiles 1,227 / 2,115 / 3,512, mean 2,595. The 9B count differs by one token.
- Forced-close share before exclusion: .055 of the 986 replies, and .040 after the path rule.

**Tokens of the kept rows** (547 rows):
- prompt p50 / p90 / max: 12,612 / 18,013 / 22,809;
- completion p50 / p90 / max: 2,276 / 6,006 / 8,088;
- 8.5 M tokens, 1.50 M of them supervised.

**First kept row:** state T4_0005, 27B sample 0, decision 7: 33 calls left, solve, prompt 9,319 tokens, target 4,711 tokens.
- The prompt opens "You are the optimizer for an engineering design problem. …" and ends with "BUDGET: 7 of 40 calls used, 33 remaining."
- The thinking starts "Let me analyze the situation carefully. Incumbent #3: 47.33 USD, feasible. …".
- The answer is a rationale, then `ACTION: BUNDLE[PLACE(U1, 50.0, 57.0); PLACE(U5, 68.0, 56.5)]` and `PARENT: #3`.
- This decision is on the path to the end incumbent.

## 2. Round composition

**The rule** (coordinator GO, 12-12; replaces item 6 of the amended order): **all** of `rows_r3.jsonl`, T4 improve included, plus the screened T4 rows of rounds 1 and 2. Round 2 of the cs3 rounds is the precedent: every earlier row was retrained together with the new rows.

`rows_r3.jsonl` is cs3's round-3 rows: 13,578 rows, sha1 `5d176e3ce9b1`, on drc `/home/wxu/dopt_9b/rows_r3/` and Drive `gdrive:dopt_backup/drc/home/dopt_9b/rows_r3/`. Lines are copied byte for byte. The dry run's mix-in file has that sha1 (job 185391).

Round-1 dry run (Orchard job 185391, 12-12 01:23; report `lab27/step2/work/dry_r1c/report.md`):

| cell | rows | tokens | supervised tokens |
|---|---|---|---|
| T4 improve, screened 27B (round 1) | 547 | 8.5 M | 1.50 M |
| T4 improve, rows_r3 | 3,326 | 45.7 M | 6.99 M |
| T4 repair | 255 | 2.0 M | 1.04 M |
| T1 improve | 1,988 | 45.1 M | 6.34 M |
| T1 repair | 974 | 17.5 M | 4.27 M |
| T2 improve | 3,553 | 41.0 M | 8.59 M |
| T2 repair | 330 | 1.8 M | 0.74 M |
| T3 improve | 2,806 | 110.3 M | 10.59 M |
| T3 repair | 346 | 8.2 M | 1.13 M |
| **all (round 1)** | **14,125** | **280.0 M** | **41.18 M** |

- **Screened rows:** .039 of rows, .030 of tokens and .037 of supervised tokens.
- **T4 improve cell** (screened + rows_r3): 3,873 rows, .274 of rows. In round 3 it was 3,326 rows, .245 of rows.
- **Steps:** 883 of 16 rows.
- **Round 2** adds its screened T4 rows. At round 1's yield (547 rows from 400 T4 states) that is about +550 rows, 8.5 M tokens and 34 steps: about 14,670 rows and 917 steps.
- **Order:** the trainer shuffles all rows together with seed 42, one pass, as in rounds 1-3.

## 3. Training (stage 72)

**Start: cs3.** The base Qwen3.5-9B @c2022362 with cs3's adapter `run3/final`, loaded as `policy.init_adapter`. AdamW is restarted, as in round 3, which started from `run2/final` (`sft9b/dopt9b_sft_r3.sh`).
- On Orchard: `$R9/adapters/run3/final`, sha1 `072eadbc…`, the adapter in `merged_run3/MERGE.json`.

**Trainer.** `llm_finetune.rl_dataxp.sft_rows` at commit 2db800e, round 3's trainer (`sft_rows.py` md5 01ae1c10, `trainer.py` f5b1cffb).
- Config: `sft9b/cfg_sft9b.yaml`, with three changes: `model.path` set to the Orchard snapshot of the same revision, `save_every 10` and `keep_adapter_every 0`. The last two affect storage only.
- Command-line values, as in round 3: `sft.epochs=1.0 sft.lr=1.0e-4 sft.warmup_ratio=<10/steps> policy.init_adapter=<run3/final> grpo.kl_reference=base grpo.offload_min_tokens=70000`.

| setting | value | source |
|---|---|---|
| LoRA | r 64, alpha 32, dropout 0, every text-tower linear layer (248 modules) | cfg_sft9b.yaml; MERGE.json `modules_merged 248` |
| optimizer | AdamW betas .9 / .999, weight decay .01, gradient clip 1.0, eps 1e-8 | cfg_sft9b.yaml; sft_rows defaults |
| batch | 16 rows per optimizer step; each row weighs the same (per-row mean NLL over its target tokens, temperature 1) | cfg_sft9b.yaml |
| passes | 1 epoch | round 3, `sft.epochs=1.0` |
| lr | peak 1e-4; linear warm-up over 10 optimizer steps; cosine to 0 at the last step | round 3 GO file (`LR=1.0e-4`, `WR=0.0117` = 10 of 849 steps); here `warmup_ratio = 9.5/steps` |
| shuffle seed | 42 | cfg_sft9b.yaml |
| checkpoints | every 10 steps, newest kept; resumable | `cfg_s2.yaml` (storage only) |

**Four H100s.** `torchrun --nproc_per_node 4`. `sft_rows` splits a step's 16 rows over the ranks and reduces the gradients, so each optimizer step still averages 16 rows.

**Stop rule.** One pass, as in rounds 1-3. The run ends at its last step, with no dev set and no early stop.

**Crossing the chain boundary.** The training resumes in the successor chain job; it does not restart.
1. **Checkpoints.** sft_rows writes a whole checkpoint every 10 optimizer steps to `step2/work/run/ckpt/step_NNNNN`: adapter, optimizer, scheduler, per-rank rng and the run fingerprint. Each is written as `step_NNNNN.tmp`, flushed, marked COMPLETE and renamed (trainer.py `save_ckpt`), so a checkpoint is either whole or absent. At about 30 s per step, at most about 5 min of training is repeated.
2. **Stop.** Chain job 184958 gets USR1 600 s before its limit (`#SBATCH --signal=B:USR1@600`, about 06:41). The chain touches `dopt_sft/USR1`. Stage 72 sees it within 30 s, sends TERM to the training process group (KILL after 400 s) and exits 75.
3. **No failure marker.** chain_v3 marks rc 75 neither done nor failed (`chain_v3.sh:44`) and clears old rc-75 markers at start (`:26`).
4. **Successor.** Job 185083 is queued `afterany:184958` and queues its own successor. It re-lists `stages/*.sh` and runs 72 again, since 72 has no marker.
5. **What the rerun reads.** `lab27s2_train.sh` skips each finished step:
   - the round-2 score, when `work/score_r2/summary.json` exists;
   - the row build, when `work/rows/SHA1SUMS` exists (`rows_s2.jsonl` is kept);
   - the training, when `work/run/DONE` exists;
   - the warm-up ratio is read back from `work/train_params.env`, written once.
   sft_rows then takes the newest COMPLETE checkpoint with an optimizer state (trainer.py `latest_ckpt`) and checks its fingerprint (config + rows). It restores adapter, AdamW state, LR schedule and rng, and continues at the next step. A changed rows file or config stops it with an error instead of training on.

**After training.** The final adapter and the reports are copied to Drive. Stage 73 merges the adapter into the base on the node's local /tmp (`rl9beval/src/merge_sft_adapter.py`, 248 modules).

## 4. Measurement (stage 73): held-out T4 only

- **Problems:** the 10 held-out T4 problems of cs3's three-seed numbers. The table drops T4_board_0044, as cs3's readout does (`run_seed3_orch_cap4v.sh:26`).
- **Seeds:** 0, 1 and 2.
- **Harness:** the same as cs3's numbers: harness 55159df (`rl9beval_orch/drc/repo_meas`), the cap4v measurement script with FAMS "T4", four TP1 vLLM 0.29.0 servers, and that script's student sampler and budget.
- **Comparison arm:** cs3's stored three-seed T4 episodes (seed 0: meas_r3 copies; seeds 1-2: `meas_cs3_s12`).
- **Target:** the after-feasibility part of S_B on T4 against cs3. This is readout D part (b): the calls from the first call at which both arms hold a feasible design, plus the .3 final term. It is computed with `cs3_seeds/readout_seed3.py`.
- **References:** both arms are scored on the rebuilt T4 references (`v4.1/T4/heldout_rev2_ref20261211.jsonl`, due about 06:30 on 12-12) once that file exists. Until then `tables_s2.sh` reads the current held-out T4 file (`meas/data/v4.1/T4/heldout_rev2.jsonl`, sha256/16 `472217f162ac69d6`). The episodes do not depend on the references, so only the table is rerun.
- **T3 is not measured in this step.**

## 5. Wall time on four H100s

**Training.** The only measured rate for this trainer and model is drc's: 2,650 tokens/s on one Blackwell GPU with causal-conv1d (rounds 2-3), about 10,600 tokens/s over four ranks. The Orchard env (`envs/kshot`: transformers 5.17.0, torch 2.13.0+cu130, peft 0.21.0, fla 0.5.2) has no causal-conv1d. The H100 rate is therefore not measured.

At 10,600 tokens/s:
- Round-1 set (280.0 M tokens, 883 steps): about 7.3 h.
- With round 2 at round 1's yield (about +8.5 M tokens): about 7.6 h.

The T3 improve rows of rows_r3 are 110 M of the 280 M tokens.

**Chain timing.** Round 2 ends about 03:50 (coordinator's read at 01:09). Stage 72 then:
1. scores round 2 and builds the rows: about 20 min, plus up to 60 min of waiting for drc's last C files;
2. starts training between about 04:10 and 05:10.

Chain job 184958 stops it about 06:41 (USR1), after about 1.5-2.5 h of training. Successor 185083 resumes from the newest checkpoint (section 3) for the remaining 5-6 h, plus its own wait in the queue.

**Measurement.** cap4v's three-seed run on all 40 problems took 1 h 24 min on the same four H100s. T4's 10 problems have the shortest prompts, so this takes under 1 h.

## 6. Numbers without a rule

| number | where | note |
|---|---|---|
| 2 samples of the 27B against 4 of cs3 | lab27_collect.py:46-49 | the collection's design; sets the 1/15 level of the both rule |
| 6 counted calls / 12 decisions per continuation | lab27_score.py:28 | inherited from stage 64 |
| 8 states per problem, at least 6 calls left | lab27_draw.py:22, :24 | the draw rule of rounds 1-3 |
| 27B effort medium, T .6 | lab27_collect.py:47-48 | not the setting of the 27B's held-out record |
| one-cent offset in the T4 log reward | lab27_reward.py:55 | stage 64's |
| peak lr 1e-4 in a round where 96 % of rows (13,578 of 14,125) are a second pass over round-3 rows | section 3 (coordinator GO: settings as in section 3) | round 3 had no second-pass rows |
| `grpo.offload_min_tokens 70000` | section 3 | round 3's value on a 96 GB card; the H100 has 80 GB |
| the H100 training rate | section 5 | not measured |
| the T4 rebuilt reference file | section 4 | due about 06:30 12-12 |
| round-2 row count | section 1.4 | exists after round 2's score |
| `save_every 10`, `keep_adapter_every 0` | cfg_s2.yaml | storage only; not part of the run's fingerprint |

## 7. Build (installed 12-12 01:26)

**Installed** in `dopt_sft/stages` by temp name + `mv`, behind stage 71:
- `72_lab27s2_train_9b.sh`, md5 `a92cf05732ddf900b684861718780275`;
- `73_evallab27s2_9b.sh`, md5 `67f1b3e540803b842ceceb26b165159c`.

`MD5SUMS_s2` (md5 `0189abf3…`) covers `build_rows_s2.py` (b651b587) and `lab27s2_train.sh` (25a21ebf). Stage 72 checks it at start.

**Folder.** Orchard `/project/community/wxu2/dopt_b1_9b/lab27/step2`. Local copy: branch `claude/upbeat-bassi-bb4a89`, `analysis/small_base_scout/rl9b_orchard/lab27_step2`.

**Storage.** Orchard `$HOME` has a shared quota of about 25 GB (du 31 GB), so nothing large goes there.
- The work dir is `lab27/step2/work` on community, about 11 GB at peak.
- The 18 GB merged model is built by stage 73 on the node's local /tmp.
- The trainer repeats a write that hits a full disk every minute (trainer.py `retry_when_full`).

| file | role |
|---|---|
| `72_lab27s2_train_9b.sh` | Chain stage 72. STOP check, MD5SUMS_s2 check, GPU-free wait. Runs `lab27s2_train.sh`. Chain USR1 gives rc 75; `step2/STOP` gives exit 0. |
| `lab27s2_train.sh` | Round-2 score (`lab27_score.py`) → `build_rows_s2.py` (harness on PYTHONPATH) → sft_rows under torchrun on 4 GPUs → Drive copy. Each step skips when its output exists. |
| `build_rows_s2.py` | Section 1 (both rule, PARENT path, E1-E5, A1-A5, H) and section 2 (all of rows_r3 plus the screened rows). Writes `report.md`, `heads.md` and `drops.jsonl`. |
| `cfg_s2.yaml` | Round 3's `cfg_sft9b.yaml` with the three storage/path changes of section 3. |
| `repo_2db800e/` | `llm_finetune` at 2db800e (git archive): round 3's trainer. |
| `73_evallab27s2_9b.sh` | Chain stage 73. Requires `step2/work/TRAIN_DONE`. Runs `eval_lab27s2.sh`. |
| `eval_lab27s2.sh` | Merge into node /tmp, 4 TP1 vLLM servers, `measure_orch_lab27s2.sh` with FAMS "T4" and seeds 0-2, then `tables_s2.sh`. |
| `measure_orch_lab27s2.sh` | `measure_orch_cap4v.sh` with the arm renamed `lab27s2_qwen35_9b` (15 diff lines, all arm names and strings). |
| `tables_s2.sh` | `readout_seed3.py` on T4: step 2 against cs3's three seeds, on the rebuilt T4 file in `refs/` when present, else the current held-out T4 file. |

**Checksums.** `MD5SUMS_s2` lists 71 files and passes `md5sum -c`; every script passes `bash -n`. The list still includes the T3 rebuilt reference file, which no script reads now.

**When the T4 file appears.** Copy trace `v4.1/T4/heldout_rev2_ref20261211.jsonl` to `step2/refs/T4_heldout_rev2_ref20261211.jsonl` and rerun `tables_s2.sh` on CPU.

## 8. lab27 round 3 on T4 states (drc GPU 4; not on the chain)

**Status (coordinator GO, 12-12).** Round 3 is no longer a fallback. It feeds a later round with more states under the both rule.
- Stage 74 is not installed while 72 and 73 are on the chain.
- The draw below runs on drc GPU 4 once round 2's drc part is done and drc can be reached from this session. Its slurm MCP connection to drc is hung; the coordinator's works.

**Disjoint T4 states left in the training problems.** The draw rule allows states with at least 6 calls left from the existing cs3 episode logs on the 50 T4 training problems.
- After rounds 1 and 2: 690 eligible.
- Round 3 takes 370, at most 8 per problem. That leaves 320 for a later round, from the same logs.
- New cs3 episodes on those problems would add more.

**Draw** (Orchard job 185389). `lab27_draw_r3.py` is `lab27_draw_r2.py` with the family set taken as an argument (md5 97c5fd49). It was run with:
- families T4, PER 8;
- ORDER_OFFSET 1600 and ROUND_OFFSET 16;
- exclusion file `states_lab27_r12.jsonl` (rounds 1 and 2, 1,600 keys).

**Result.**
- 370 T4 states on 50 problems; 690 eligible after the exclusion.
- No overlap with rounds 1-2.
- 6 problems are short of 8 states: boards 0000 (3), 0048 (6), 0076 (1), 0080 (6), 0088 (1), 0104 (1).
- Units: 740 g27 and 1,110 cs3.
- File `lab27/states_lab27_r3.jsonl` (md5 970cbf4b). The earlier T3+T4 draw is kept as `states_lab27_r3_t3t4.jsonl`.

**Files.**
- `lab27/lab27_chain_r3.sh` (b1d5da00): `lab27_chain_r2.sh` with run3, states_lab27_r3, tag r3chain and MD5SUMS_r3. It uses the same collector, `lab27_collect.py` 2ed5d7ca.
- `lab27/MD5SUMS_r3`: collector, `lab27_draw_r3.py`, states file, chain script.
- `lab27/run3`: front-to-back order.
- `step2/74_lab27r3_9b.sh` (aaa4a47f): `71_lab27r2_9b.sh` with run3. `run3/STOP` stops it, and the stage exits 0 so the chain moves on.

These are the Orchard-chain files. On drc GPU 4 the same collector and states file run like round 2's drc side (`run2_drc`): a new run dir `run3_drc` and the STOP check, with C files synced to Orchard.

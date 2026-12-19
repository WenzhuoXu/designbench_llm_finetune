# rs1k build page (2026-12-14)

Scope: method and data only.

RL stage "rs1k" = stage rs1 (chain stage 87) run again in full with a KL term of 0.05 to its start model cs3, and its
held-out measurement (stage 88's). Decision of 12-14; rs1 was stopped at update 8 when the share of replies at the
8,000-token think budget rose from .038 to .195 with KL 0 (`PORT.md` of branch `claude/rl-newsets-build-6e407a`).
**Installed on Orchard 12-14 11:03:38 EST** as chain stages `98_rs1k_9b.sh` and `99_evalrs1k_9b.sh`; nothing was
started on the GPUs. Times are Orchard's clock.

## 1. Installed files

| file (under `/project/community/wxu2`) | md5 |
|---|---|
| `dopt_sft/stages/98_rs1k_9b.sh` | e9dac05bfc34a2cf419521963ef4d33f |
| `dopt_sft/stages/99_evalrs1k_9b.sh` | a5790f47ca4bb4cd82668b0885d9eeb8 |
| `dopt_b1_9b/impl_rs1k/` (20 files + `MD5SUMS`) | `MD5SUMS` d908e55a8875692460780f4a0c8666f1 |
| `dopt_b1_9b/impl_rs1k/configs/b1_9b.yaml` | 24022a6683795d45babe8eb79d6dccac |
| `dopt_b1_9b/impl_rs1k/dopt_rl/trainer.py` | 92f255f955a326de8216b19d00a57b2c |
| `dopt_b1_9b/rs1_prep/START_rs1k.env` | 17560ff14f5c7e6d95a369ef05aaa0b7 (sha1 f9f32010ce6500ec2914055d0c408c23c88e5161) |
| `dopt_b1_9b/rs1_prep/eval_rs1k.sh` | 129d65644cec8349ef5d31b2a589b6ed |
| `dopt_b1_9b/rs1_prep/readouts_rs1k.sh` | bd05207f93d8b847f79d7f05ad20e402 |
| `dopt_b1_9b/rs1_prep/MD5SUMS_evalk` | 2369564119ac5353be3c66ffddb155cd |

Each was installed by temp name + `mv` (`up_k/install_k.sh`); no CR character in any of them. The installer's own
comparison before and after: stages 86-97, `eval_rs1.sh`, `readouts_rs1.sh`, `measure_orch_rs1.sh`, `MD5SUMS_eval`,
`START.env`, `START.env.cs3`, `SPEC.env`, `HELDOUT.md5`, `HARNESS_RS1.md5`, `T1PUB_STACK.md5`, `rs1/START_USED.env`
and the trees `impl_rs1` and `impl_t4d1` (their `MD5SUMS` pass) are unchanged by md5. `MD5SUMS_eval` (stage 88) and
`MD5SUMS_evalk` pass. Copies of the installed files: `installed/` beside this page.

## 2. Which code tree, and why

rs1k runs `dopt_b1_9b/impl_rs1k`, a new tree. Neither existing tree gives rs1's mode with KL by configuration:

| tree | rs1's mode | KL reference pass that survives the first backward |
|---|---|---|
| `impl_rs1` (rs1's; `MD5SUMS` md5 51f5c5a7) | yes | no: `dopt_rl/trainer.py` a60dfc47 has no `_compute_ref_log_prob` override |
| `impl_t4d1` (t4d1c's; `MD5SUMS` md5 83822e56) | no | yes: `dopt_rl/trainer.py` 3f79d25d lines 558-576 |

- `impl_t4d1` does not run rs1's draw: its `pool.py` (36cef424, impl_cap5fv's sampler) has no `dopt_families` key, and
  rs1's family keys stop at line 418 (`assert f in FAMILIES`, FAMILIES = T1..T4: "cap1 keys name unknown family
  T1pub"); its harness worker imports `t4val` and its agent loop calls the end op with the valuation.
- The config is a file inside the tree in either case (`b1_stage_9b.sh` line 194: `--config-path=$IMPL/configs`).

**Why stage 66's first start failed, and what the override removes.** Stage 66 (cap5fv, KL on, `bypass_mode: true`,
no override) started 12-11 05:55 and failed at 06:22 with rc 7 at step 0: "RuntimeError: attempting to assign a
gradient with dtype 'c10::BFloat16' to a tensor with grad_dtype 'Float'" (`dopt_sft/logs/66_cap5fv_9b.184508.log`).
FSDP2 fixes each parameter group's original and reduce dtype at the group's first forward, from the parameters that
require grad at that moment. With `bypass_mode: true` there is no old-log-prob pass, so the first forward of a trainer
worker process is veRL's KL reference pass (`repo_verl/verl/trainer/ppo/v1/trainer_base.py` 1696-1710), which runs
with the adapter off (`no_lora_adapter`, PEFT `disable_adapter`: `requires_grad` False on every LoRA weight). The
gradients are then reduced in bf16, and assigning them to the fp32 LoRA weights (`model_dtype: fp32`) fails in the
first backward. The override runs one adapter-on forward of the batch before the first reference pass of the process,
so the first forward sees the LoRA weights trainable; it writes only `log_probs`, which the stock reference pass
overwrites next, and then calls the stock pass. It runs once per trainer process (`_fsdp_mp_warm`) and only under LoRA
(`ref_in_actor`). The same 20 lines ran in impl_cap5fv2 (stage 66's second start, 06:51-11:02, rc 0) and in t4d1c's 18
updates.

## 3. impl_rs1k against impl_rs1, file by file

| file | impl_rs1k md5 | against impl_rs1 |
|---|---|---|
| `configs/adv_scale_seed_9b_u1.json` | ad9fa4d3 | equal |
| `configs/adv_scale_seed_rs1.json` | 14bad9db | equal |
| `configs/agent_loops_9b.yaml` | 844403cf | equal |
| `configs/b1_9b.yaml` | 24022a66 | **changed** (rs1: 3edc983f) |
| `dopt_rl/__init__.py` | f9650276 | equal |
| `dopt_rl/adv.py` | 8e341b68 | equal |
| `dopt_rl/agent_loop.py` | 38e405ab | equal |
| `dopt_rl/harness_worker.py` | 0d8cfc7d | equal |
| `dopt_rl/losses.py` | 7eb47ad1 | equal |
| `dopt_rl/pairs.py` | f33897d0 | equal |
| `dopt_rl/pool.py` | dcfdafa3 | equal |
| `dopt_rl/ref_adapter.py` | 9d87a6ca | equal |
| `dopt_rl/reward.py` | 4a42cede | equal |
| `dopt_rl/trainer.py` | 92f255f9 | **changed** (rs1: a60dfc47) |
| `scripts/b1_stage_9b.sh` | 463a56e7 | equal |
| `scripts/ckpt_backup_loop.sh` | 3db8a119 | equal |
| `scripts/host_solver_check.sh` | e1028781 | equal |
| `scripts/make_pool_rs1.py` | fd408496 | equal |
| `scripts/phase_times.py` | 8572ca75 | equal |
| `scripts/progress_rule.py` | eaa57592 | equal |

- `dopt_rl/trainer.py`: 20 lines inserted before `_update_actor` (new lines 467-486) = lines 558-577 of
  `impl_t4d1/dopt_rl/trainer.py` byte for byte (the method `_compute_ref_log_prob` and its blank line). Nothing else.
- `configs/b1_9b.yaml`: one line replaced by three, plus an 11-line comment header:

  ```
  -    use_kl_loss: false            # ... not used
  +    use_kl_loss: true             # rs1k: KL to the start; reference under LoRA = model.path without the adapter ... = cs3 (merged_run3)
  +    kl_loss_coef: 0.05            # rs1k (decision 12-14): t4d1c's value (run2k's)
  +    kl_loss_type: low_var_kl
  ```

  Every other key is rs1's: `loss_agg_mode: seq-mean-token-mean` (t4d1c ran `token-mean`; run2k ran KL 0.05 /
  low_var_kl under `seq-mean-token-mean`, `impl_r2k/configs`), `bypass_mode: true`, lr 1e-5, LoRA r64 / a128,
  `adv_version: c`, `dopt_fam_counts` 103 / 14 / 11, `dopt_fam_fix_lrn` 52/51, 7/7, 6/5, `dopt_k_calls` 2,
  `ppo_mini_batch_size` 384, `save_freq` 1. The KL term enters as `policy_loss += kl_loss * 0.05`
  (`verl/workers/utils/losses.py` 172-182), averaged by the same `loss_agg_mode` and over the same padded batch as
  the policy term.

## 4. Stage 98 against stage 87, setting by setting

| setting | stage 87 (rs1) | stage 98 (rs1k) |
|---|---|---|
| code tree | `dopt_b1_9b/impl_rs1` | `dopt_b1_9b/impl_rs1k` (section 3) |
| KL | 0 (`use_kl_loss: false`) | 0.05, `low_var_kl`, to cs3 (adapter-off pass on `merged_run3`) |
| config check at start | requires `use_kl_loss: false` | requires `use_kl_loss: true`, `kl_loss_coef: 0.05`, `kl_loss_type: low_var_kl` |
| run directory | `dopt_b1_9b/rs1` | `dopt_b1_9b/rs1k` (new: fresh LoRA, optimizer, sampler; `adv_scale.json` seeded at the first start) |
| Drive folder of the checkpoints | `orchard/project/dopt_b1_9b/rs1` | `orchard/project/dopt_b1_9b/rs1k` (from the run directory's name, `b1_stage_9b.sh` line 66) |
| start file | `rs1_prep/START.env`; the stage waits for it (stage 86_z's rule writes it) | `rs1_prep/START_rs1k.env`, installed; no wait, no rule; exit 2 if missing |
| start model | cs3 (`merged_run3`) by the rule's choice | cs3 (`merged_run3`), fixed: the file is `rs1/START_USED.env` byte for byte (same sha1 f9f32010) |
| stage name in logs and markers | `87_rs1_9b` | `98_rs1k_9b` |

Unchanged (same lines of the stage file, same files read): pool `pool_rs1` (sha1 20892ee9, checked), harness
`harness_rs1` (`HARNESS_RS1.md5`), T1pub stack (`T1PUB_STACK.md5`), `SPEC.env` (families T1pub T3 T4), the draw
(T1pub 103 / T3 14 / T4 11 of 128 starts x 4 siblings), 2-call window, estimator c, the scale seed
`configs/adv_scale_seed_rs1.json` (T3|repair .982, T4|repair 1.466; T1pub|repair its own range of the first update),
lr 1e-5, LoRA r64 / a128, `DOPT_B1_PR_WINDOW=6` (first decision after 18 updates), `rs1k/STOP_REQUEST`, checkpoint
every update with its Drive backup, the host solver lines on a new host, `phase_times_u1.txt` after update 1, the USR1
boundary (exit 75, resume from the last checkpoint), the exit codes.

## 5. Stage 99 against stage 88

| setting | stage 88 | stage 99 |
|---|---|---|
| run measured | `dopt_b1_9b/rs1` (waits on `rs1/DONE`) | `dopt_b1_9b/rs1k` (`rs1k/DONE`), the last checkpoint N |
| output directory | `dopt_b1_9b/rs1_eval` | `dopt_b1_9b/rs1k_eval` (Drive `orchard/project/dopt_b1_9b/rs1k_eval`) |
| eval script | `rs1_prep/eval_rs1.sh` | `rs1_prep/eval_rs1k.sh` = the same file with the run, the output directory, the node `/tmp` name and the arm names changed |
| readouts | `rs1_prep/readouts_rs1.sh` | `rs1_prep/readouts_rs1k.sh` = the same file with the same renames |
| arm | `rs1_qwen35_9b_g<N>` | `rs1k_qwen35_9b_g<N>` |
| tables | `rs1_eval/tables/pair3_rs1_vs_start_{T1pub,T4,T3}.md` (+ `readout_*`, `pair_rs1_start_*`) | `rs1k_eval/tables/pair3_rs1k_vs_start_{T1pub,T4,T3}.md` (+ `readout_rs1k_*`, `readout_start_*`, `pair_rs1k_start_*`) |
| file list checked at start | `MD5SUMS_eval` | `MD5SUMS_evalk` (`eval_rs1k.sh`, `readouts_rs1k.sh`, `measure_orch_rs1.sh`) |
| stop file | `rs1_eval/STOP` | `rs1k_eval/STOP` |

Unchanged: `measure_orch_rs1.sh` (6c72dd0e; cs3's settings, B 40, think force-closed at 8,000), held-out files
`rs1_prep/heldout/{T1pub,T4,T3}.jsonl` (`HELDOUT.md5`): T1pub 4 x 3, T4 v4.2 10 x 3, T3 10 x 3; the pairing with cs3's
stored episodes in the three folders stage 88 used, `rs1_prep/start_ref/cs3/{T1pub,T4,T3}` (named in the start file,
so no start-model run); `t4pair3.py` / `pair3_fam.py` with the (a) before / (b) after-both-feasible split, se over
problems and over seeds; the adapter conversion and merge on `merged_run3` in the node's `/tmp`; four TP1 vLLM
servers; per-decision checkpoints and the USR1 boundary (exit 75).

## 6. How the chain picks the stages up

`dopt_sft/chain_v3.sh` (job 185745 on orchard-community-4; successor 186248 queued) lists `stages/*.sh` in sorted
order after every stage end and runs the first one with neither a `.done` nor a `.failed` marker. `98_rs1k_9b.sh`
and `99_evalrs1k_9b.sh` sort after `97_evalt4d1c2_9b.sh`, so they run after 97 with no change to the chain. At the
install stage 93 had ended (10:53:32) and stage 94 was running; 95-97 had no marker. Job 185745 started 12-14
06:42:33 with a 24 h limit and USR1 10 minutes before it: a stage 98 still running at about 06:32 on 12-15 exits 75
and the successor job resumes it from its last checkpoint.

## 7. Expected time per update

| part | value | source |
|---|---|---|
| generation | 724-814 s (update 1: 748 s), bound by ngspice on 64 CPUs | rs1 `logs/train_gpg.log` `timing_s/gen`, updates 1-8; `PORT.md` |
| training step (`update_actor`) | 709-869 s | rs1 `timing_s/update_actor`, updates 1-8 |
| rs1 step without KL | 1,490-1,690 s | rs1 `timing_s/step`, updates 1-8 |
| KL reference pass | about 150-200 s per update | t4d1c `timing_per_token_ms/ref` .0164-.0172 (32-41 s on 1.9-2.5 M tokens) x rs1's 9.1-11.7 M tokens per update (`perf/total_num_tokens`) |
| first forward before the first reference pass | once per trainer start; 43 s on t4d1c's 2.3 M-token batch | t4d1c `timing_s/fsdp_first_forward`, update 1 |
| rs1k step | about 1,640-1,890 s (27-32 min) | sum; not measured |

The rule's first decision (18 updates) then falls 8.2-9.5 h after the stage's start. Stage 98 writes
`rs1k/phase_times_u1.txt` after update 1; the measured reference pass is `timing_s/ref` in `rs1k/logs/train_gpg.log`.

## 8. Every file created

Orchard:
- `dopt_sft/stages/98_rs1k_9b.sh`, `dopt_sft/stages/99_evalrs1k_9b.sh`
- `dopt_b1_9b/impl_rs1k/` (`MD5SUMS`, `configs/` 4 files, `dopt_rl/` 10 files, `scripts/` 6 files)
- `dopt_b1_9b/rs1_prep/START_rs1k.env`, `eval_rs1k.sh`, `readouts_rs1k.sh`, `MD5SUMS_evalk`
- `dopt_b1_9b/rs1_prep/up_k/gen_k.py`, `up_k/install_k.sh`, `up_k/out/` (the built copies of all of the above)

The stages create at run time: `dopt_b1_9b/rs1k`, `dopt_b1_9b/rs1k_eval`, their Drive folders.

Repository (this branch): this page, `up_k/gen_k.py`, `up_k/install_k.sh`, `installed/` (the two stage files, the
four `rs1_prep` files, and the tree's `MD5SUMS`, `configs/b1_9b.yaml`, `dopt_rl/trainer.py`).

Build method: `gen_k.py` ran on the Orchard login node and made every file from the installed originals by exact
replacements, each asserted (stage 87 -> 98, stage 88 -> 99, `eval_rs1.sh`, `readouts_rs1.sh`, `impl_rs1`, the
override cut from `impl_t4d1/dopt_rl/trainer.py`).

Read on the login node after the install (no GPU): `bash -n` of the four scripts; the yaml parses to KL 0.05 /
low_var_kl / seq-mean-token-mean; `dopt_rl.trainer` of `impl_rs1k` imports under `envs/verl` and
`DoptTrainerSync._compute_ref_log_prob` resolves above veRL's `PPOTrainerSync` method. Not run: any rollout, any
training step, the reference pass in rs1's mode, the stage files themselves.

## 9. Not as the task wrote it

1. **KL was not a configuration-only change** (section 2). The new tree and its 20-line trainer method were reported
   before building and approved by the coordinating session on 12-14.
2. **Start file.** Stage 98 reads a new file `rs1_prep/START_rs1k.env` (the bytes rs1 started from) instead of
   `rs1_prep/START.env`, and does not wait for it.
3. **Two more files than the two stages**: `eval_rs1k.sh` and `readouts_rs1k.sh` with the list `MD5SUMS_evalk`,
   because stage 88's scripts carry rs1's run and output directories. The paired tables are named
   `pair3_rs1k_vs_start_<F>.md`.
4. **No earlier worker's files** were found on Orchard (no `*rs1k*` name; nothing newer than 10:32 in `rs1_prep`,
   `t4d1_prep`, `dopt_sft/stages`, `dopt_sft/code` except stage 93's `.done`).
5. The think-budget figures quoted for KL 0.05 (.006-.016 over t4d1c's 18 updates) come from a run with
   `loss_agg_mode: token-mean`; rs1k keeps rs1's `seq-mean-token-mean`, as decided.

## 10. rs1k2: the same stage from the t4d1c step 38 start (order of 12-14 evening)

Decision: the mixed-family run builds on the T4 result instead of starting again from cs3. t4d1c (T4 discrete-choice
RL from cs3) stopped by its progress rule at update 38; held-out T4 at step 38 against cs3: stage reading .669 vs .616
(`dopt_b1_9b/t4d1c2_eval/tables/`). **Installed 12-14 23:04:35 EST** as chain stages `98a_rs1k2_9b.sh` and
`98b_evalrs1k2_9b.sh`.

**Amendment of about 23:30 (coordinator): the start is left open.** The training path (which checkpoint each stage
starts from) is settled first; the start of this run may be another checkpoint than t4d1c step 38; rs1k keeps running
and is not stopped. **State since 12-14 23:09:51: the files are installed and stage 98a waits for one file,
`dopt_b1_9b/rs1_prep/START_rs1k2.env`, which does not exist.** The t4d1c-38 start is kept as the prepared candidate
`rs1_prep/START_rs1k2.env.t4d1c38`. `rs1k/STOP_REQUEST` is not written; stage 98 runs untouched.

### 10.1 Installed files

| file (under `/project/community/wxu2`) | md5 |
|---|---|
| `dopt_sft/stages/98a_rs1k2_9b.sh` | 7aa2d9f687c7e7b9ff20835a181c225a (since 23:09:51, waits for the start file; the 23:04 file with the fixed start was 9ee016bb) |
| `dopt_sft/stages/98b_evalrs1k2_9b.sh` | 35525aff8c26032b975a552466b7e6de |
| `dopt_b1_9b/rs1_prep/START_rs1k2.env` | **absent: written last, the stage waits for it** |
| `dopt_b1_9b/rs1_prep/START_rs1k2.env.t4d1c38` (candidate; was `START_rs1k2.env` 23:04-23:09) | 5ee40c1171c629cdb2cb92ac5f0a5107 (sha1 eeccbc4fbae9b486e9cc3a2f813ba38a2a122989) |
| `dopt_b1_9b/rs1_prep/REF2_rs1k2.env` | 54b5e863a52f17523edcbc787f886c7b |
| `dopt_b1_9b/rs1_prep/eval_rs1k2.sh` | 6e0b9048a32b5f2b88cc5162e86ad49f |
| `dopt_b1_9b/rs1_prep/readouts_rs1k2.sh` | 18d096a1dd9322571933e9a635c92900 |
| `dopt_b1_9b/rs1_prep/MD5SUMS_evalk2` | 02ef09e9371a088e8ec69b47ee9b9b3e |
| `dopt_b1_9b/merged_t4d1c38/` (17 files, 18 GB) | `MERGE.json` 9783ff892ef56d8d83354a07835973f7 |
| `dopt_b1_9b/merged_t4d1c38.SHA1SUMS` | 16c166c83715082cbcae9b73f11616de |

Each by temp name + `mv` (`up_k2/install_k2.sh`; the merged directory by `merge_sft_adapter.py`'s own `.tmp` +
rename), no CR character. The installer's comparison before and after: stages 93-99 (98 and 99 included),
`eval_rs1k.sh`, `readouts_rs1k.sh`, `measure_orch_rs1.sh`, `MD5SUMS_evalk`, `START_rs1k.env`, `SPEC.env`,
`HELDOUT.md5`, `HARNESS_RS1.md5`, `T1PUB_STACK.md5`, `rs1k/START_USED.env`, `merged_run3/MERGE.json`,
`merged_run3.SHA1SUMS` and the tree `impl_rs1k` (its `MD5SUMS` passes) are unchanged by md5; `MD5SUMS_evalk` (stage
99) and `MD5SUMS_evalk2` pass. Copies: `installed_k2/` beside this page.

Two files of the 23:04 install were replaced at 23:09:51 for the amendment (`up_k2/install_k2b.sh`), which is not
"new files only": stage 98a by rename-over (atomic), and `START_rs1k2.env` renamed to `START_rs1k2.env.t4d1c38`.
Checked first: no stage had read either (no `98a` / `98b` chain log or marker, no `rs1k2` directory, the chain log's
last line stage 98's start); every other file unchanged by md5 before and after. The 23:04 stage file is kept as
`rs1_prep/up_k2/withdrawn/98a_rs1k2_9b.sh.fixedstart`.

### 10.2 The start

**Open.** Stage 98a reads one file, `rs1_prep/START_rs1k2.env`, and waits for it with stage 87's seven lines (log
"waiting for ... (the start-model decision); GPUs idle until it is written", a look every 20 s, exit 75 at a chain
USR1). The file is written last by temp name + `mv`, in `START_rs1k.env`'s form:

- `START_MODEL` = a stored merged directory with `MERGE.json` (a `<dir>.SHA1SUMS` beside it is checked on the first
  start of each chain job), or `START_ADAPTER` + `START_ADAPTER_SHA1` with a node-local `START_MODEL`: that form
  merges the adapter on the Qwen3.5-9B snapshot on the node, so it fits an adapter trained on the base, not one
  trained on cs3. An adapter trained on cs3 needs a stored merged directory, made as `merged_t4d1c38` was (310 s).
- `START_NAME`, `REF_NAME` and `START_REF_{T1pub,T4,T3}` for stage 98b.

The run directory binds to the file's sha1 at the first start (`rs1k2/START_USED.sha1`).

Prepared candidate, `rs1_prep/START_rs1k2.env.t4d1c38`:

`dopt_b1_9b/merged_t4d1c38` = t4d1c step 38 merged on cs3, a stored merged directory with `MERGE.json`, the form cs3
itself has (`merged_run3`), so stage 98's code runs unchanged and a later chain job on another node needs no merge.
Made 12-14 22:56-23:01 by `rl9beval_orch/drc/rl9beval/src/merge_sft_adapter.py` (CPU, `--dry-run` first; log
`rs1_prep/up_k2/merge_t4d1c38.log`): `--base dopt_b1_9b/merged_run3 --adapter dopt_b1_9b/t4d1c2_eval/adapter_step38
--expect-modules 248`. Adapter sha1 2df093e33c6575187c29c22d3bc786d553da9800 (checked before the merge; r 64, alpha
128, scale 2; converted by stage 97 from `t4d1c/ckpt_gpg/global_step_38/actor`); 248 modules merged; the same command
stage 97 ran into the node's `/tmp` for its measurement. `merged_t4d1c38.SHA1SUMS`: the 13 small files and shard 4
hashed at install, shards 1-3 with the sha1 the merge script took when it wrote them; stage 98a checks the whole list
on the first start of each chain job. The 12 non-weight files other than `MERGE.json` are byte-equal to
`merged_run3`'s. The fresh LoRA (r64 / a128) sits on this model, so the KL 0.05 reference pass (adapter off) is the
t4d1c-38 model.

Not measured: t4d1c step 38 on held-out T1pub and T3 (it was trained on T4 only). No such episodes are stored and
stage 98b does not produce them.

### 10.3 Stage 98a against stage 98

| setting | stage 98 (rs1k) | stage 98a (rs1k2) |
|---|---|---|
| start file | `rs1_prep/START_rs1k.env`, installed; exit 2 if missing | `rs1_prep/START_rs1k2.env`, written last; the stage waits for it (stage 87's wait lines) |
| start model | cs3 (`merged_run3`) | open; candidate t4d1c step 38 on cs3 (`merged_t4d1c38`) |
| KL 0.05 reference | cs3 | the start model |
| run directory | `dopt_b1_9b/rs1k` | `dopt_b1_9b/rs1k2` (fresh LoRA, optimizer, sampler; `adv_scale.json` from the same seed file) |
| Drive folder | `orchard/project/dopt_b1_9b/rs1k` | `orchard/project/dopt_b1_9b/rs1k2` |
| stage name | `98_rs1k_9b` | `98a_rs1k2_9b` |

The diff of the two stage files is these three assignments (`RUN`, `ME`, `ST`), the seven wait lines in place of the
one abort line, and the comment header. Unchanged: tree `impl_rs1k` (MD5SUMS checked), `pool_rs1`, `harness_rs1`, T1pub stack, `SPEC.env`, draw 103 /
14 / 11, 2-call window, estimator c, lr 1e-5, KL .05 `low_var_kl`, `DOPT_B1_PR_WINDOW=6`, `rs1k2/STOP_REQUEST`,
checkpoint every update with its Drive backup. The comment on the `use_kl_loss` line of `impl_rs1k/configs/b1_9b.yaml`
still names cs3 as the reference; the reference is `model.path` = the start file's `START_MODEL`.

### 10.4 Stage 98b against stage 99

| setting | stage 99 | stage 98b |
|---|---|---|
| run measured | `rs1k` (`rs1k/DONE`) | `rs1k2` (`rs1k2/DONE`), the last checkpoint N, merged on `merged_t4d1c38` in the node's `/tmp` |
| output | `dopt_b1_9b/rs1k_eval` | `dopt_b1_9b/rs1k2_eval` (Drive `orchard/project/dopt_b1_9b/rs1k2_eval`) |
| scripts, file list | `eval_rs1k.sh`, `readouts_rs1k.sh`, `MD5SUMS_evalk` | `eval_rs1k2.sh`, `readouts_rs1k2.sh`, `MD5SUMS_evalk2` (+ `measure_orch_rs1.sh`, `REF2_rs1k2.env`) |
| arm | `rs1k_qwen35_9b_g<N>` | `rs1k2_qwen35_9b_g<N>` |
| reference episodes | cs3's stored (`rs1_prep/start_ref/cs3/{T1pub,T4,T3}`) = the run's start | cs3's stored, the same three folders; cs3 is not this run's start, so the start file carries `REF_NAME=cs3` beside `START_NAME=t4d1cg38` |
| tables | `pair3_rs1k_vs_start_<F>.md` | `rs1k2_eval/tables/pair3_rs1k2_vs_cs3_{T1pub,T4,T3}.md` (+ `readout_rs1k2_<F>`, `readout_cs3_<F>`, `pair_rs1k2_cs3_<F>`) |
| second T4 reference | none | t4d1c step 38's 30 stored held-out T4 episodes: `pair3_rs1k2_vs_t4d1cg38_T4.md` (+ `readout_t4d1cg38_T4`, `pair_rs1k2_t4d1cg38_T4`) |
| stop file | `rs1k_eval/STOP` | `rs1k2_eval/STOP` |

The second T4 pairing is included. The readout script takes the reference from the start file (`START_ENV`,
`START_REF_T4`), so it needed names only: `readouts_rs1k2.sh` names its titles and tables by `REF_NAME`, and
`eval_rs1k2.sh` calls it a second time with `START_ENV=rs1_prep/REF2_rs1k2.env FAMS=T4` (4 added lines; a failure of
that call does not change the stage's exit code, as for the first call). The 30 episodes
(`t4d1c2_eval/meas/runs/sft/episodes_T4/t4d1c_qwen35_9b_g38`) were measured by stage 97 with the same
`measure_orch_rs1.sh` on the same `rs1_prep/heldout/T4.jsonl`, seeds 0-2, and carry the same 30 file names as cs3's.
Unchanged: `measure_orch_rs1.sh`, the held-out files, `t4pair3.py` / `pair3_fam.py`.

### 10.5 Chain order and the end of the cs3-start run

`ls stages/*.sh | sort` (the chain's own listing) gives `98_rs1k_9b.sh`, `98a_rs1k2_9b.sh`, `98b_evalrs1k2_9b.sh`,
`99_evalrs1k_9b.sh`: after stage 98 ends the chain picks 98a, then 98b, then 99.

- Stage 99 (the measurement of the cs3-start run) can be skipped by its own first check: a file
  `dopt_b1_9b/rs1k_eval/STOP` makes it log "rs1k_eval/STOP present: nothing to do" and exit 0. Written 23:04 and
  renamed to `rs1k_eval/STOP.held` at 23:10 after the amendment (no stage had read it), so stage 99 is as installed
  while rs1k is not stopped; renaming it back restores the skip.
- Stage 98 is ended by its own stop file `dopt_b1_9b/rs1k/STOP_REQUEST`. `b1_stage_9b.sh` looks for it every 20 loop
  rounds (about 10 minutes), stops the trainer, writes `rs1k/DONE` and exits 0, so no `.failed` marker is written.
  **Not written as of 12-14 23:10.** The coordinator's log line of 22:58 in `analysis/overnight_20261204.md` records a
  later message to this session (f645f3b4: the new-start stage files to be installed with the start left open, rs1k
  not to be stopped); it had not been delivered when the install finished, so stage 98 was left running untouched
  (update 2 in progress, step 1 checkpointed 22:51 and on Drive 22:54).
- State since 23:10: when stage 98 ends for any reason, the chain starts 98a, which waits for `START_rs1k2.env` with
  the GPUs idle; 98b and 99 are behind it. Hand-over once the start is sent: write `START_rs1k2.env` (last file), then
  `rs1k_eval/STOP` and `rs1k/STOP_REQUEST` on the coordinator's order.

### 10.6 Think budget on held-out T4 (stored episodes, `~/rs1_genread/think_heldout.py`, CPU read)

| model | decisions | ending on the 8,000-token think budget | before the first feasible design | after |
|---|---|---|---|---|
| cs3 (`rs1_prep/start_ref/cs3/T4`, 30 episodes) | 1,226 | .077 (95) | .350 (62 of 177) | .031 (33 of 1,049) |
| t4d1c step 38 (`t4d1c2_eval/meas/.../t4d1c_qwen35_9b_g38`, 30 episodes) | 1,255 | **.048 (60)** | .207 (29 of 140) | .028 (31 of 1,115) |
| rs1 step 8 | | .194 (figure of the order of 12-14; not re-read here) | | |

t4d1c step 38: 18 of 30 episodes have at least one budget end (cs3: 17 of 30); mean think tokens per decision 2,710
(cs3 2,812).

### 10.7 First update of rs1k2 against rs1k's

rs1k2 has not started (12-14 23:10). rs1k's first update (`rs1k/logs/train_gpg.log` step 1, `phase_times_u1.txt`;
stage start 22:14:14, checkpoint 22:51:14), the line rs1k2's is to be read against:

| quantity | rs1k update 1 |
|---|---|
| `timing_s/gen` | 674 s |
| `timing_s/ref` (KL reference pass, with the one-time adapter-on forward of 184 s inside it) | 350 s |
| `timing_s/update_actor` | 795 s |
| `timing_s/update_weights` / `save_checkpoint` | 21 s / 15 s |
| `timing_s/step` | 1,899 s |
| `perf/total_num_tokens` | 11.19 M (997 rows, 735 trained) |
| `dopt/think_end/budget` | .040 |
| `dopt/invalid_frac` | .057 |
| `actor/kl_loss` (coef .05) | 4.4e-5 |
| `dopt/progress_fixed` | .166 |

### 10.8 Files created for rs1k2

Orchard: the nine entries of 10.1; `dopt_b1_9b/rs1_prep/up_k2/` (`gen_k2.py`, `install_k2.sh`, `merge_t4d1c38.log`,
`out/` with the built copies; for the amendment `gen_k2b.py`, `install_k2b.sh`, `out_b/`, `withdrawn/`);
`dopt_b1_9b/rs1k_eval/STOP.held`. `dopt_b1_9b/rs1k/STOP_REQUEST` is not written. The stages create
`dopt_b1_9b/rs1k2`, `dopt_b1_9b/rs1k2_eval` and their Drive folders.

Repository: `up_k2/` (the four scripts), `installed_k2/`.

Build method: `gen_k2.py` on the login node, every file from the installed rs1k files by exact replacements, each
asserted. The merge ran on the login node (310 s, CPU). Not run before the chain started it: any step of stage 98a or
98b, the second readout call.

## 11. Path of 12-14 23:55: lab27 step 8 first, rs1k2 from it

Path (`analysis/training_path_20261215/PATH.md`): cs3 -> lab27 step 8 (SFT) -> rs1k (RL, start = step 8) -> t4d1 (RL,
start = that rs1k checkpoint). Nothing starts from cs3 or from t4d1c step 38 any more. **Installed 12-14 23:58:56
EST:** the lab27 step-8 training as chain stage `98_0_lab27s8_train_9b.sh`; it ends by writing
`rs1_prep/START_rs1k2.env`, the file stage 98a waits for.

### 11.1 Installed files

| file (under `/project/community/wxu2`) | md5 |
|---|---|
| `dopt_sft/stages/98_0_lab27s8_train_9b.sh` | 94d63b3fd267c9b959fe53bc2803e6a4 |
| `dopt_b1_9b/lab27/step8/lab27s8_train.sh` | efb610587af88fe4b1c8e480957f90b5 |
| `dopt_b1_9b/lab27/step8/s8_ckpt_backup_loop.sh` | 66465b73554ebc7f751eb29b3d3e8feb |
| `dopt_b1_9b/lab27/step8/START_rs1k2.env.lab27s8` (copied to `rs1_prep/START_rs1k2.env` at the stage's end) | 5381f6adaa60204a8495bf93b20c43a7 |
| `dopt_b1_9b/lab27/step8/MD5SUMS_s8` (the three files above; checked by stage and script at start) | 1e58eebf8c2bd45c36998fcdef0ba574 |
| `dopt_b1_9b/lab27/step8/work/rows/rows_s8.jsonl` | sha1 9b928884b89772cfd43575755d02625ede1bcf19 (11,416 lines, 1,845,401,178 bytes) |
| `dopt_b1_9b/lab27/step8/work/rows/t1c_flash/rows_t1c.jsonl` | sha1 936081fba9afefa3c5c2e22169c791fac20ae24c (574 lines) |
| `dopt_b1_9b/rs1_prep/eval_rs1k2.sh` (replaces the 23:04 file 6e0b9048) | 3a3038170287b71cdbaa938a2fc64d54 |
| `dopt_b1_9b/rs1_prep/MD5SUMS_evalk2` (replaces 02ef09e9; now three files, no reference file) | 188970e00965b62232c1f6dbb3d70138 |
| `dopt_b1_9b/rs1_prep/REF2_rs1k2.env` (replaces 54b5e863; `REF_FAMS="T4"` and comment) | e81bfb95acac099c82c57511319a6add |
| `dopt_b1_9b/rs1_prep/REF_PARENT_rs1k2.env.lab27s8` (candidate, see 11.4) | cce46e6d75d0110c6d71b4f517eaf08d |

Unchanged: `98a_rs1k2_9b.sh` (7aa2d9f6), `98b_evalrs1k2_9b.sh` (35525aff), `readouts_rs1k2.sh` (18d096a1),
`measure_orch_rs1.sh`. `up_s8/install_s8.sh`: `lab27/step8` built under a temp name and renamed in, each file by
temp name + `mv`, no CR character; the installer's md5 comparison before and after (stages 94-99, 98a, 98b,
`eval_rs1k.sh`, `readouts_rs1k.sh`, `readouts_rs1k2.sh`, `measure_orch_rs1.sh`, `MD5SUMS_evalk`, `START_rs1k.env`,
`SPEC.env`, `impl_rs1k/MD5SUMS`, `rs1k/START_USED.env`, step 7's `MD5SUMS_s7`, `cfg_s7.yaml`, `lab27s7_train.sh`,
rows `SHA1SUMS`): unchanged; `MD5SUMS_s2`, `MD5SUMS_s7`, `MD5SUMS_s8`, `MD5SUMS_evalk2` pass. Copies:
`installed_s8/` beside this page.

Not "new files only": `eval_rs1k2.sh`, `MD5SUMS_evalk2` and `REF2_rs1k2.env` of the 23:04 install were replaced by
rename-over (point 2 of the order: the parent reference as a file written before 98b runs). No stage had read them
(checked first: no chain log or marker of 98a / 98b, no `rs1k2` or `rs1k2_eval` directory, the chain log's last line
stage 98's start). The 23:04 files are in `rs1_prep/up_s8/withdrawn/`.

### 11.2 The rows

`rows_s8.jsonl` = step 7's `rows_s7.jsonl` (9,120 lines, sha1 f803116e, as built) followed by the Flash T1pub file
`rows_t1c.jsonl` (574 lines, sha1 936081fb, fetched from Drive `lab27/x2_flash/score_1214_2203/t1c/`) four times,
step 7's `NREP=4` rule. The first build gave 11,416 lines, 1,845,401,178 bytes, sha1 9b928884...: the file the drc
run trains on, no ordering difference. Built at install on the login node (`cat`); the script checks line count and
sha1 at every start and does not train on another file.

### 11.3 Stage and script against stage 94 / `lab27s7_train.sh`

Stage `98_0_lab27s8_train_9b.sh` = stage 94 with the names changed and nothing else (`diff`: `S7` -> `S8`
directory, `MD5SUMS_s7` -> `MD5SUMS_s8`, script name, stage name, the `/tmp` start-mark name): `ub_guard`, STOP file
`lab27/step8/STOP`, md5 checks, the wait for free GPUs, `setsid` start, chain USR1 -> stop the tree, exit 75.

`lab27s8_train.sh` = section 3 of `lab27s7_train.sh` (md5 12d7d78f) and nothing of its sections 1, 2, 4, 5:

| | step 7 | step 8 |
|---|---|---|
| rows | built by the script (collection, scoring, NREP) | `work/rows/rows_s8.jsonl`, checked by sha1 |
| trainer, config, command line | `llm_finetune.rl_dataxp.sft_rows` of `step2/repo_2db800e`, `cfg_s7.yaml` (md5 400b4f3e) | the same files, read in place |
| init | `adapters/run3/final` (sha1 072eadbc), step 0 | the same |
| lr, pass, LoRA | 1e-4, one pass, r 64 / alpha 32 | the same |
| steps of 16 | 570 | 714 |
| warm-up | `warmup_ratio` = 9.5 / steps = 10 steps (.0166666667) | the same rule, .0133053221 |
| checkpoints | every 10 steps, newest complete one resumed (`save_every 10`, `keep_last 1`) | the same |
| every 50th checkpoint to Drive | the recovery kit's side process `s7_ckpt_backup_loop.sh` | `s8_ckpt_backup_loop.sh`, started by the script, Drive `lab27/step8/orchard_ckpt` |
| caches | `step7/work/cache`, seeded from step 6 | `step8/work/cache`, seeded from step 7's (triton, tilelang) at install |
| at the end | `keep/` to Drive, held-out T1pub measurement and tables | `keep/` (final adapter, `trainer.log`, `metrics.jsonl`, `config.resolved.json`, rows `SHA1SUMS`) to Drive `lab27/step8/orchard_keep`; merge; start file |

After training: `merge_sft_adapter.py` (dry run, then the merge, `--expect-modules 248`) of `work/run/final` on the
Qwen3.5-9B snapshot into `dopt_b1_9b/merged_lab27s8` (`MERGE.json`), then `dopt_b1_9b/merged_lab27s8.SHA1SUMS` (the
four shards with the sha1 the merge wrote, the other 13 files hashed), then `rs1_prep/START_rs1k2.env` by temp name +
`mv`. A Drive push that fails is logged and the files stay in `lab27/step8/work/keep`; the stage goes on to the merge.
Each part is skipped when its output exists, so the stage resumes in the successor chain job at any point (exit 75 at
the chain's USR1, as stage 94). No held-out measurement on Orchard.

The start file (`START_rs1k2.env.lab27s8`): `START_MODEL=/project/community/wxu2/dopt_b1_9b/merged_lab27s8`,
`START_NAME=lab27s8`, `REF_NAME=cs3`, `START_REF_{T1pub,T4,T3}` = cs3's stored folders `rs1_prep/start_ref/cs3/<F>`.

### 11.4 Stage 98b's references

- Main tables: rs1k2's episodes against cs3's stored episodes, as installed (`pair3_rs1k2_vs_cs3_<F>`).
- Parent reference (lab27 step 8's own held-out episodes, measured on drc): one file,
  `rs1_prep/REF_PARENT_rs1k2.env`, read by `eval_rs1k2.sh` when it exists at the readout. It is installed as the
  candidate `REF_PARENT_rs1k2.env.lab27s8` (`REF_NAME=lab27s8`, `REF_FAMS="T1pub"`,
  `START_REF_T1pub=rs1_prep/start_ref/lab27s8/T1pub`). **Expected: the 12 files `<problem>__s{0,1,2}.jsonl` of the drc
  arm `lab27s8_qwen35_9b` in `/project/community/wxu2/dopt_b1_9b/rs1_prep/start_ref/lab27s8/T1pub`** (same file names
  as `start_ref/cs3/T1pub`); once they are there the candidate is renamed to `REF_PARENT_rs1k2.env` (tables
  `pair3_rs1k2_vs_lab27s8_T1pub`). T4 / T3 of step 8: add `START_REF_T4` / `START_REF_T3` lines and the family to
  `REF_FAMS` if drc measures them.
- T4 pairing with t4d1c step 38: kept as a secondary table (`REF2_rs1k2.env`, `pair3_rs1k2_vs_t4d1cg38_T4`).
- Code change for this: in `eval_rs1k2.sh` the one `if` block that read `REF2_rs1k2.env` is a loop over the two
  reference files, each with its own families (`REF_FAMS`) and log; `readouts_rs1k2.sh` is unchanged. The reference
  files are not in `MD5SUMS_evalk2`, so they can be written until 98b's readout.

### 11.5 Chain order

`ls stages/*.sh | sort`: `98_0_lab27s8_train_9b.sh` is first of the 98 group in the C locale (before `98_rs1k_9b.sh`,
which carries its marker by then) and in en_US.UTF-8 alike (`98_0`, `98a`, `98b`, `98_rs1k`); after stage 98's end the
first stage without a marker is 98_0, then 98a, 98b, 99.

### 11.6 Hand-over 12-15 00:04 (Orchard clock)

Done after the install was md5-verified: `rs1k_eval/STOP.held` renamed back to `rs1k_eval/STOP` (stage 99 skips itself)
and `rs1k/STOP_REQUEST` written 23:59:05 by temp name + `mv` (update 3 saved 23:49 and on Drive 23:51:07; update 4 was
in progress and is not kept). No signal to chain or stage; no `.failed` marker in `stages/`.

| time | source | line |
|---|---|---|
| 00:04:00 | `rs1k/LOG.txt` | `STOP: progress: mode gpg_mix1_advc, 4 batches (< 18); continue (STOP_REQUEST file); stopping phase gpg at step 3` |
| 00:04:30 | `rs1k/LOG.txt` | `B1 finished by the progress rule` (the script's fixed text; the stop was the file) |
| 00:04:47 | `dopt_sft/LOG.txt` | `stage 98_rs1k_9b END rc=0` |
| 00:04:47 | `dopt_sft/LOG.txt` | `stage 98_0_lab27s8_train_9b START` |
| 00:04:58 | `lab27/step8/LOG.txt` | `train: 11416 rows, 714 steps of 16, warmup_ratio 0.0133053221 (= 10 warm-up steps), init .../adapters/run3/final; newest checkpoint:` (none: step 0) |
| 00:06:03 | `work/run` created | weights loaded on the four cards; step-0 checkpoint 00:06:42 |
| 00:09:24 | `work/trainer.log` | step 6/714 |

- **rs1k (cs3 start) ended at update 3**: `rs1k/ckpt_gpg/global_step_3`, Drive
  `orchard/project/dopt_b1_9b/rs1k/ckpt_gpg/global_step_3`; `98_rs1k_9b.done` written.
- **GPUs without a model: about 2 minutes** (trainer stopped 00:04:00-00:04:30, step-8 weights on the cards by
  00:06:03).
- **Speed = step 7's:** steps 1-6 took 22, 27, 24, 24, 18, 24 s (mean 23.2 s; step 7: about 24.5 s). No compile wait
  on the first steps (caches seeded from step 7). Four cards at 100 %, 54.6-65.2 GB each; peak 59.5 GiB in a step.
  Loss of steps 1-6: .64-.73 per row.
- **Expected end:** 714 steps x 23-24.5 s from 00:06:43 = training ends about 04:40-05:00 on 12-15; Drive copy, merge
  and SHA1SUMS a few minutes more; `START_rs1k2.env` and the start of stage 98a about 05:00-05:10. Chain job 186248
  reaches its limit about 12:28 (USR1 ten minutes before): the step-8 stage is done by then; 98a carries over by its
  own exit 75.

### 11.7 Files created for this order

Orchard: the entries of 11.1; `dopt_b1_9b/lab27/step8/` (scripts, `work/rows`, `work/cache`, `logs`);
`dopt_b1_9b/rs1_prep/up_s8/` (`gen_s8.py`, `install_s8.sh`, the five source files, `out/`, `withdrawn/`);
`dopt_b1_9b/rs1k/STOP_REQUEST`; `dopt_b1_9b/rs1k_eval/STOP` (renamed back). The stage creates
`lab27/step8/work/{run,keep,trainer.log,train_params.env}`, `dopt_b1_9b/merged_lab27s8`,
`dopt_b1_9b/merged_lab27s8.SHA1SUMS`, `rs1_prep/START_rs1k2.env` and the Drive folders `lab27/step8/orchard_ckpt`,
`lab27/step8/orchard_keep`. Not used by the path any more, left in place: `merged_t4d1c38` (18 GB),
`START_rs1k2.env.t4d1c38`.

Repository: `up_s8/`, `installed_s8/`.

Not run before the chain started it: any part of `lab27s8_train.sh` (training command, Drive copy, merge, SHA1SUMS,
start-file write), the changed reference loop of `eval_rs1k2.sh`.

## 12. Path stage 3 (t4d1p) and the parent reference of 98b (order of 12-15 09:30)

State read 12-15 09:29-09:37 (Orchard clock): stage 98_0 ended rc=0 at 04:33:58 (4 h 29 min); `merged_lab27s8`,
`merged_lab27s8.SHA1SUMS` and `START_rs1k2.env` written; stage 98a (rs1k2 from lab27 step 8) running since 04:33:58,
update 10 saved, no `STOP_REQUEST`. **Installed 12-15 09:37:27:** chain stages `98c_t4d1p_9b.sh` (path stage 3) and
`98d_evalt4d1p_9b.sh` (its held-out T4 measurement), and 98b's parent-reference file.

### 12.1 Installed files

| file (under `/project/community/wxu2`) | md5 |
|---|---|
| `dopt_sft/stages/98c_t4d1p_9b.sh` | 1e2b029d2b4fecb202a443593a36c287 |
| `dopt_sft/stages/98d_evalt4d1p_9b.sh` | 2b64d668344aebcd8970d9035d9631eb |
| `dopt_b1_9b/t4d1p_prep/decide_start_t4d1p.sh` (the start rule) | 437dea4a489f0b05901ab1b6f928f6d8 |
| `dopt_b1_9b/t4d1p_prep/start_rule_t4d1p.py` (rule d: 98b's table and episodes) | 8de0b97697aa344c361bab4c678e0155 |
| `dopt_b1_9b/t4d1p_prep/eval_t4d1p.sh` | ff4bc8f7840626811780a0e39a1289eb |
| `dopt_b1_9b/t4d1p_prep/MD5SUMS_stage_p` (the three files above and `t4d1_prep`'s `score_t4d1.sh`, `merge_start_t4d1.sh`, `start_rule_t4d1.py`, `SPEC.env`, `kit/KIT.md5`; checked by 98c and 98d at start) | c4f363e1d2881b13889d912244f0f3d0 |
| `dopt_b1_9b/rs1_prep/REF_PARENT_rs1k2.env` | db4d7415797594ea786a0cc950bcc73f |
| `dopt_b1_9b/rs1_prep/start_ref/lab27s8/T1pub/` (12 episodes; md5 list `start_ref/lab27s8.T1pub.MD5SUMS`) | rclone check against Drive: 0 differences |

New files only (`up_p3/install_p3.sh`; `t4d1p_prep` built under a temp name and renamed in, each file by temp name +
`mv`, no CR character). The installer's md5 comparison before and after over every stage file, every script / env /
md5 list of `rs1_prep` and `t4d1_prep`, `impl_t4d1/MD5SUMS`, `t4d1c/QUOTAS.json`, `rs1k2/START_USED.env`: unchanged;
`MD5SUMS_stage_c2`, `impl_t4d1/MD5SUMS`, `MD5SUMS_evalk2`, `MD5SUMS_stage_p` pass. Chain order (`ls | sort`, C locale
and en_US.UTF-8): 98a, 98b, 98c, 98d, then 99 (skipped by `rs1k_eval/STOP`). Copies: `installed_p3/`.

### 12.2 Parent reference of 98b (order A)

`REF_PARENT_rs1k2.env` (read by `eval_rs1k2.sh` at the readout, section 11.4): `REF_NAME=lab27s8`,
`REF_FAMS="T1pub T4 T3"`, `START_REF_<F>=rs1_prep/start_ref/lab27s8/<F>`. 98b then writes, beside the cs3 tables
(`pair3_rs1k2_vs_cs3_<F>`), `pair3_rs1k2_vs_lab27s8_<F>` for T1pub ((a) / (b)), T4 and T3.

- T1pub: 12 files from Drive `lab27/step8/meas/orchard_adapter/T1pub/runs/sft/episodes_T1pub/lab27s8_qwen35_9b`,
  placed 09:32 (same 12 file names as cs3's; header: adapter 053da83278f3 merged on base; think budget reached on 9
  of 485 decisions, .019).
- T4 and T3: not on Drive at 09:37. They go to `rs1_prep/start_ref/lab27s8/T4` and `.../T3` (30 files each,
  `<problem>__s{0,1,2}.jsonl`) when drc has them; new folders, no file edit. A family whose folder is empty at 98b's
  readout gives a logged readout error for that family only.
- The candidate `REF_PARENT_rs1k2.env.lab27s8` (T1pub only) of section 11 is not used.

### 12.3 Stage 98c against stage 96

Method unchanged: `impl_t4d1` (MD5SUMS checked), `harness_rs1`, kit, `pool_t4d1` (sha1 58c8e09b), `SPEC.env` (K_T4 2),
`b1_9b_t4d1` config (KL 0.05 to the start model, fresh LoRA r64, lr 1e-5, checkpoint every update), flat-progress rule
with stage 96's window (`DOPT_B1_PR_WINDOW=12`: first decision at update 36), stop file `t4d1p/STOP_REQUEST`.
`impl_t4d1/scripts/b1_stage_9b.sh` has no think-budget stop of its own (its md5 equals `impl_rs1k`'s); the think line
acts through `STOP_REQUEST`, as for t4d1c. `diff` of the code against stage 96:

| | stage 96 | stage 98c |
|---|---|---|
| run dir | `t4d1c`, continued from step 17 (`CONT_FROM`, `DONE` rename) | `t4d1p`, new run from update 0; those lines removed |
| first check | `rs1/DONE` | `MD5SUMS_stage_p`; `rs1k2/DONE` or `98a_rs1k2_9b.failed` |
| start | `t4d1_prep/START_cs3.env` | `t4d1p/START.env`, written at the first start by `decide_start_t4d1p.sh` (12.4); a chain USR1 during the rule exits 75 |
| quotas | `quotas_t4d1.py` on the pool report and rs1's log lines | `t4d1c/QUOTAS.json` copied after its `pool_sha1` is compared with `SPEC.env` (the counts of record; rs1's log lines went with the storage loss) |
| `fin_cache` seed | from `t4d1/fin_cache` | from `t4d1c/fin_cache` (finishes keyed by problem and design) |

Unchanged lines: impl / config / harness / kit / pool checks, finisher import, `merge_start_t4d1.sh`,
`START_USED.sha1` binding, SHA1SUMS check of the start model in the background, `adv_scale.json` seed, host solver
lines, exports, the loop with chain USR1 -> exit 75, phase times after update 1. The run resumes across the chain
boundary from its last checkpoint (`resume_mode auto`), with `START.env` already written.

### 12.4 Where the start rule is implemented

`t4d1p_prep/decide_start_t4d1p.sh` (run by 98c on the node's CPU when `t4d1p/START.env` is absent), reading files only:

| | condition read from | outcome |
|---|---|---|
| a | `stages/98a_rs1k2_9b.failed`; `rs1k2/DONE`; `rs1k2/ckpt_gpg/latest_checkpointed_iteration.txt` | failed / missing -> fallback |
| b | last stop line of `rs1k2/LOG.txt` (`[b1] STOP: ...`): must carry the rule's `STOP (flat for two windows)` | a stop by `rs1k2/STOP_REQUEST` (the think line, or any other) -> fallback |
| c | `stages/98b_evalrs1k2_9b.done`, `rs1k2_eval/meas/EVAL_DONE`, no `rs1k2_eval/STOP` | 98b failed or not complete -> fallback |
| d | `start_rule_t4d1p.py`: `rs1k2_eval/tables/pair3_rs1k2_vs_lab27s8_T1pub.json`, `pairs.rs1k2.cells.all.a.mean` (three-seed paired (a), rs1k2 - lab27 step 8); think-budget rate = decisions with `reply.think_end == "budget"` over all decisions of rs1k2's 12 / 30 / 30 held-out episodes per family | (a) < 0, a rate > .15 in any family, or table / episodes missing -> fallback |
| else | | checkpoint start |

- **Checkpoint start:** rs1k2's last checkpoint N (the update the rule stopped at); 98b's converted adapter
  `rs1k2_eval/adapter_stepN` (converted here if absent) merged on rs1k2's own start `merged_lab27s8` into
  `dopt_b1_9b/merged_rs1k2g<N>` with `MERGE.json` and `merged_rs1k2g<N>.SHA1SUMS` (`merge_sft_adapter.py`, 248 modules;
  about 5 minutes, GPUs idle). `START_NAME=rs1k2g<N>`, `START_REF_T4` = 98b's 30 T4 episodes of rs1k2.
- **Fallback:** `START_MODEL=dopt_b1_9b/merged_lab27s8`, `START_NAME=lab27s8`, `START_REF_T4=rs1_prep/start_ref/lab27s8/T4`.
- A failed merge of a chosen checkpoint ends the stage (exit 3, log line); it is not turned into a fallback.
- **Which start and why:** `t4d1p/START.env` (`START_RULE=checkpoint|fallback`, `START_REASON='...'`), copied by the
  stage to `t4d1p/START_USED.env`; one line in `t4d1p/LOG.txt` (`[b1] start rule: start = ...`) and in the stage's chain
  log; rule d's numbers in `t4d1p/START_RULE.json`.
- Run on stored files at install: `start_rule_t4d1p.py` on lab27 step 7's T1pub table and cs3's episodes gives (a)
  -.0047 and rates T1pub .006, T4 .077 (95 of 1,226, the figure of 10.6), T3 .068; `decide_start_t4d1p.sh` into a
  scratch run directory on the login node wrote a fallback `START.env` (reason "rs1k2/DONE is missing"), which sources
  cleanly. The checkpoint branch (conversion, merge, SHA1SUMS) has not run.

### 12.5 Stage 98d and `eval_t4d1p.sh`

98d = stage 97 with the names changed and the continuation checks removed. `eval_t4d1p.sh` = `eval_t4d1c2.sh` with run
`t4d1p`, output `t4d1p_eval`, arm `t4d1p_qwen35_9b_g<N>` (scorer arm `t4d1pg<N>`), merged on the run's start
(`t4d1p/START_USED.env`). Tables in `t4d1p_eval/tables`, the same three readings and before / after-both-feasible split:
`score_t4d1pg<N>_vs_cs3.md` (cs3's stored episodes) and `score_t4d1pg<N>_vs_<start>.md` with `<start>` = `rs1k2g<M>`
(98b's T4 episodes) or `lab27s8` (step 8's T4 episodes from drc), each with its `target_*.json` line. Without the
start's 30 episodes in `START_REF_T4` the second table is left out with a log line. Resumes across the chain boundary
as stage 97 (per-decision checkpoints, exit 75).

### 12.6 Expected times and rs1k2's first update

- rs1k2: about 27 min an update; update 18 and the rule's first decision about 13:00; chain job 186248 ends about
  12:28 (98a exits 75, successor 186350 reruns it).
- 98b after rs1k2's stop: three families on four cards (stage 97, T4 alone, took 57 min).
- 98c: start rule and merge about 5-8 min; then t4d1c's pace, about 7.5 min an update (t4d1c updates 32-38), first
  rule decision at update 36 = about 4.5 h after its start at the earliest.

rs1k2 update 1 (`rs1k2/phase_times_u1.txt`, `train_gpg.log`) against rs1k update 1 (10.7):

| | rs1k (cs3 start) | rs1k2 (step-8 start) |
|---|---|---|
| `timing_s/gen` | 674 s | 716 s |
| `timing_s/update_actor` | 795 s | 773 s |
| `timing_s/update_weights` / `save_checkpoint` | 21 / 15 s | 20 / 15 s |
| `timing_s/step` | 1,899 s | 1,907 s |
| `dopt/think_end/budget` | .040 | .031 |
| `dopt/invalid_frac` | .057 | .033 |

### 12.7 Files created for this order

Orchard: the entries of 12.1; `dopt_b1_9b/rs1_prep/up_p3/` (`gen_p3.py`, `install_p3.sh`, the three source files,
`out/`). The stages create `dopt_b1_9b/t4d1p`, `dopt_b1_9b/t4d1p_eval`, for a checkpoint start
`dopt_b1_9b/merged_rs1k2g<N>` and its SHA1SUMS, scorer files under `dopt_b1_9b/t4d1_score`, and the Drive folders
`orchard/project/dopt_b1_9b/t4d1p` and `.../t4d1p_eval`. Repository: `up_p3/`, `installed_p3/`.

## 13. Step 8's held-out T4 / T3 episodes and its T4 table against cs3 (follow-up of 12-15 09:55)

### 13.1 Episodes placed (parent reference of 98b, fallback reference of 98d)

Placed 12-15 09:54 from Drive `lab27/step8/meas/orchard_adapter/<F>/runs/sft/episodes_<F>/lab27s8_qwen35_9b`
(rclone check 0 differences, 30 files each; new folders by temp name + `mv`; md5 lists
`rs1_prep/start_ref/lab27s8.T4.MD5SUMS`, `.T3.MD5SUMS`):

| folder | files | think budget reached (all / before first feasible / after) |
|---|---|---|
| `rs1_prep/start_ref/lab27s8/T3` | 30, the same file names as cs3's | .058 (70 of 1,200) / .100 / .055 |
| `rs1_prep/start_ref/lab27s8/T4` | 30, **9 of Orchard's 10 problems** | .047 (58 of 1,244) / .172 / .032 |

**The T4 problem sets differ by one board.** Orchard's T4 v4.2 held-out file (`rs1_prep/heldout/T4.jsonl`, md5
6b967bd3, sha256 26ee7d1898394dc8; the file cs3, t4d1c and stage 98b are measured on) holds boards 0018 0024 0025 0031
0044 0051 0057 0084 0091 **0108**; drc's `heldout_prelim.jsonl` holds **0060** in the place of 0108. The nine shared
boards carry the same `problem_sha` in step 8's and in cs3's episode headers. Board 0060 is not in the T4 train file
(`T4_v42_train_prelim.jsonl`, 50 problems) and in neither RL pool. Step 8 has no episodes on board 0108.

What this means for the installed stages (no file changed):
- 98b's parent table on T4 (`pair3_rs1k2_vs_lab27s8_T4`, `t4pair3.py`): pairs the problems both sides have at every
  seed = 9 problems, lists 0108 as missing, ignores the 0060 files. T1pub and T3: complete sets.
- 98d with a fallback start (`START_REF_T4` = this folder): the scorer skips the 0060 episodes, so the table against
  the start has 27 pairs. With a checkpoint start the reference is 98b's own 30 episodes.
- The folder becomes a full set when `T4_board_0108__s{0,1,2}.jsonl` of step 8 are added to it (three episodes on
  drc, Orchard's held-out file); the three 0060 files can stay.

### 13.2 Step 8 against cs3 on held-out T4 (9 shared problems x 3 seeds, B 40, stored episodes)

Written 12-15 10:01 by `rs1_prep/up_p3b/s8_t4_table.sh` on the chain job's node (`srun --overlap`, nice 19, 8 worker
processes, no GPU; 392 finishes in 4.8 min). Tables in `/project/community/wxu2/dopt_b1_9b/lab27/step8/meas_t4/tables/`
(copies in `s8_t4_tables/` beside this page).

T4 v4.2 scorer of `t4d1c2_eval/tables` (`score_lab27s8p9_vs_cs3.md`; scorer arm `lab27s8p9`), S_40, se over problems:

| reading | step 8 (27 episodes) | step 8 - cs3, d | (a) before both feasible | (b) after both feasible |
|---|---|---|---|---|
| raw | .650 (.016) | +.023 (.017) | -.002 (.005) | +.025 (.016) |
| finish of the incumbent | .670 (.017) | +.024 (.017) | -.003 (.006) | +.027 (.017) |
| stage (best over classes) | .671 (.017) | +.023 (.018) | -.003 (.006) | +.026 (.017) |

27 pairs, none with a side never feasible; step 8 has a feasible design in 27 of 27 episodes (cs3: 29 of its 30 on
ten problems, S_40 raw / incumbent finish / stage .597 / .614 / .616 on ten problems). Stage (b) with both standard
errors (`target_lab27s8p9_vs_cs3.json`): **+.026, se over problems .017, se over seeds .031**.

Three-seed paired raw S_B (`pair3_lab27s8_vs_cs3_T4.md`, `t4pair3.py` as stage 98b runs it):

| problems | step 8 S_B | cs3 S_B | d (se problems; se seeds) W/L | (a) | (b) |
|---|---|---|---|---|---|
| 9 | .650 | .627 | +.023 (.017; .034) 5/4 | -.002 (.005; .017) | +.025 (.016; .032) |
| 8, without board 0044 | .653 | .638 | +.015 (.016; .030) 4/4 | -.006 (.003; .014) | +.021 (.017; .028) |

Per seed (9 problems): d +.090, +.000, -.021; (b) +.074, +.036, -.035. Beside lab27 step 5's (b) +.042 (se .012):
step 8's (b) is +.025 on nine problems, with the seeds apart by more than the estimate.
Raw readouts (`pair_lab27s8_cs3_T4.md`): first feasible call +1.07 (se .95, n 27) against cs3; feasible designs of 40
-.07 (se 1.41). Think budget reached on the 27 paired episodes: .041 (46 of 1,116 decisions; before the first feasible
design .175 = 20 of 114; after .026) against cs3's .077 (.350 before, .031 after, ten problems).

The first start of the script ran as eight copies at once (the `srun` line carried no task count); seven ended at the
cs3 scoring step and one ran through. Checked afterwards: the scorer directory's `score_cs3.md` and `score_cs3.json`
are byte-equal to stage 97's copies, `ext_lab27s8p9.json` holds 27 episodes, `meas_t4/common` holds the 27 links. The
scorer arm `lab27s8` is unused, so stage 98d scores the reference folder itself.

Files created: `rs1_prep/start_ref/lab27s8/{T4,T3}`, the two md5 lists, `rs1_prep/up_p3b/` (script, srun log),
`lab27/step8/meas_t4/`, and in `dopt_b1_9b/t4d1_score` the arm `lab27s8p9` (extraction, finishes, score, pair, table).

## 14. Stage 98e: the path's end-of-line reading (order of 12-15 18:30)

Installed 12-15 18:35:17 behind 98d (chain order from there: 98c_t4d1p_9b running, 98d_evalt4d1p_9b, 98e_evalpath_9b,
99 skipped). New files only, temp name + `mv`, no CR; existing files' md5s unchanged; `MD5SUMS_stage_p` and
`MD5SUMS_evalk2` pass. The next stage names 98f ... 98z sort between 98e and 99.

| file | md5 |
|---|---|
| `dopt_sft/stages/98e_evalpath_9b.sh` | 5e0df939cc0acb029d426c2ea4dd20f8 |
| `dopt_b1_9b/t4d1p_prep/eval_path.sh` | 49d7b03b952a904e6a265171762c55fc |
| `dopt_b1_9b/t4d1p_prep/readouts_path.sh` | b5675ac90a2949b52655bd3a9874469b |
| `dopt_b1_9b/t4d1p_prep/MD5SUMS_path` (the two above, `measure_orch_rs1.sh`, the T2pub held-out file, `readout_s5.py`, `pair_s5.py`, `pair3_fam.py`) | 39c115abd05675b8af5432a599c4d786 |

Build: `up_p4/gen_p4.py` makes the stage from the installed 98b stage and `eval_path.sh` from the installed
`rs1_prep/eval_rs1k2.sh` by asserted replacements (`installed_p4/`); `readouts_path.sh` is written new on the lines of
`readouts_rs1k2.sh`.

**What it measures.** The checkpoint t4d1p stops at (`t4d1p/ckpt_gpg`, last checkpoint, after `t4d1p/DONE`), converted
and merged on the run's start (`merged_rs1k2g17`) in the node's `/tmp`; 4 TP1 vLLM servers; `measure_orch_rs1.sh` with
cs3's settings; held-out T1pub (4 x 3), T3 (10 x 3), T2pub (10 x 3), B 40, CONC 30; arm `t4d1p_qwen35_9b_g<N>` (98d's
arm name); output `dopt_b1_9b/path_eval` (`meas/`, `tables/`, `LOG.txt`). T4 is not measured (98d).

**T2pub is in.** On Orchard: the family in `harness_rs1` (`t2pub_airfoil/env.py`, md5 equal to `harness_r5`'s), XFOIL in
`dopt/solvers/xfoil`, the labelled held-out file `lab27/step5/data/T2pub_v1_heldout_lab.jsonl` (10 problems, md5
d74694f2; the file lab27 step 5 and cs3 were measured on), cs3's 30 stored episodes `lab27/step5/cs3_ref/T2pub`.
`dopt.solver_check` on that file under `harness_rs1` on the chain node: exact, bitwise. Stored T2pub episodes exist
for cs3 only; lab27 step 8 and rs1k2 step 17 have none (Drive's step-8 folder holds T1pub, T3, T4; 98b measured
T1pub, T4, T3). The stage therefore measures T2pub on those two as well, after the main measurement, from their merged
weights on disk (`merged_rs1k2g17` -> `path_eval/meas_ref_rs1k2g17`, `merged_lab27s8` -> `path_eval/meas_ref_lab27s8`,
methods `rs1k2_qwen35_9b_g17`, `lab27s8_qwen35_9b`), same script and settings. `touch path_eval/SKIP_T2PUB_REFS`
leaves out the ones not yet started; a failed one is logged and the readouts still run.

**Tables** (`path_eval/tables`, per family F and reference REF in cs3, lab27s8, rs1k2g17):
`pair3_t4d1p_vs_<REF>_<F>` (three-seed paired S_B: total d, (a), (b), se over problems and over seeds),
`pair_t4d1p_<REF>_<F>` and `readout_*` (raw quantities, feasible counts), `think_<F>.txt` (think budget reached, all
four arms). References: cs3 `rs1_prep/start_ref/cs3/{T1pub,T3}`, `lab27/step5/cs3_ref/T2pub`; lab27 step 8
`rs1_prep/start_ref/lab27s8/{T1pub,T3}`; rs1k2 step 17 `rs1k2_eval/meas`. The readout script was run once on stored
episodes on the node (rs1k2 step 17 and lab27 step 5 as stand-in arms, output in `/tmp`, removed): all tables written
for the three families.

**Drive.** `gbk.sh` to `orchard/project/dopt_b1_9b/path_eval` after the episodes and after the tables, as 98b.

**Resume, stop.** As 98b: chain USR1 -> rc 75, the rerun re-merges in the new job's `/tmp` and resumes from the
per-decision checkpoints (`meas/EVAL_DONE`, `meas_ref_*/EVAL_DONE` mark finished parts); `touch path_eval/STOP` ends it
with exit 0.

**Expected duration.** Main measurement 72 episodes: about 60-70 min (98b: 72 episodes in 71 min; lab27 step 5's T4 +
T2pub, 60 episodes, 44 min). The two T2pub reference measurements: about 20-25 min each with the server start.
Readouts and Drive: about 2 min. Total about 1 h 50 min to 2 h after 98d ends.

## 15. Stages 98f / 98g: path stage 4 = the rs1k repair RL, second pass (order of 12-15 19:20)

Installed 12-15 19:20:58 behind 98e (98e was installed at 18:35, section 14). Chain order from there: 98c_t4d1p_9b
(running, update 33 at 19:21), 98d_evalt4d1p_9b, 98e_evalpath_9b, 98f_rs1k3_9b, 98g_evalrs1k3_9b, 99 skipped. New
files only (a new directory `dopt_b1_9b/rs1k3_prep` moved into place, stage files by temp name + `mv`, 98g before
98f), no CR; existing files' md5s unchanged; `MD5SUMS_evalk2`, `MD5SUMS_stage_p`, `MD5SUMS_path`, `impl_rs1k/MD5SUMS`
pass.

| file | md5 |
|---|---|
| `dopt_sft/stages/98f_rs1k3_9b.sh` | 7d6ca9db03ec2bf12b78cde42413e21e |
| `dopt_sft/stages/98g_evalrs1k3_9b.sh` | c4415d355580d621963dea48228677f5 |
| `rs1k3_prep/decide_start_rs1k3.sh` | 1c1084d099af3da5844dcc00e6f33306 |
| `rs1k3_prep/start_rule_rs1k3.py` | de4d743207c42367b96c8bd16c044be1 |
| `rs1k3_prep/eval_rs1k3.sh` | de98db70036c5b0d18dd20acdd79027b |
| `rs1k3_prep/readouts_rs1k3.sh` | 0663e534c5ad464eea3eeb55445fb00f |
| `rs1k3_prep/REF_cs3_rs1k3.env` | abee5768ce43e7e1c78d34677315520a |
| `rs1k3_prep/MD5SUMS_stage_k3` (decide script, rule) | ad9588286a4b60c3e7198c3e8daf135f |
| `rs1k3_prep/MD5SUMS_evalk3` (eval, readouts, cs3 reference file, `measure_orch_rs1.sh`) | 410e076482807405da9a4f633a3f79be |

Build (`up_p5/gen_p5.py`, asserted replacements; `installed_p5/`): 98f from the installed 98a stage, 98g from the 98b
stage, `eval_rs1k3.sh` from `rs1_prep/eval_rs1k2.sh`, `readouts_rs1k3.sh` from `rs1_prep/readouts_rs1k2.sh`.

### 15.1 Training, 98f (run `dopt_b1_9b/rs1k3`)

98a with the run directory changed and the wait for a start file replaced by the stage's own start rule. Unchanged:
`impl_rs1k` (MD5SUMS checked), pool_rs1 (sha1 of SPEC.env), harness_rs1, T1pub stack, draws 103 / 14 / 11, 2-call
window, reward.py, fresh LoRA r64 / alpha 128 and optimizer, KL .05 low_var_kl to START_MODEL, lr 1e-5, estimator c,
progress window 6 (first decision at update 18), `rs1k3/STOP_REQUEST` (the think line), checkpoint every update with
its Drive backup, chain USR1 -> rc 75 and resume from the last checkpoint.

**Where the start rule is.** `rs1k3_prep/decide_start_rs1k3.sh` (run by 98f at its first start, node CPU, a chain USR1
during it gives rc 75 and the rerun decides again) with `rs1k3_prep/start_rule_rs1k3.py` for the numbers. It writes
`rs1k3/START.env` last (copied to `START_USED.env`, sha1-bound as in 98a), `rs1k3/START_RULE.json` and a
`[b1] start rule:` line in `rs1k3/LOG.txt`. Start = t4d1p's stop checkpoint merged on t4d1p's start
(`merged_rs1k2g17`) into `dopt_b1_9b/merged_t4d1pg<N>` (MERGE.json; `merged_t4d1pg<N>.SHA1SUMS`, 17 files), START_NAME
`t4d1pg<N>`, unless the first of these holds, which is then the reason written:

| | condition | read from |
|---|---|---|
| a | stage 98c failed, `t4d1p/DONE` missing, no checkpoint | `stages/98c_t4d1p_9b.failed`, `t4d1p/` |
| b | t4d1p ended otherwise than by its progress rule | last `[b1] STOP:` line of `t4d1p/LOG.txt` lacks `STOP (flat for two windows)` |
| c | 98d did not complete | `stages/98d_evalt4d1p_9b.done`, `t4d1p_eval/meas/EVAL_DONE`, `t4d1p_eval/STOP` |
| d | T4 (b) of t4d1p - its start, point estimate below 0 | `t4d1p_eval/tables/target_t4d1pg<N>_vs_rs1k2g17.json`, `mean` (stage S_40 part (b), 98d's scorer); table or the 30 T4 episodes missing counts as c |
| d | held-out think-budget rate of t4d1p above .15 in a family measured | 98d's T4 episodes; 98e's T1pub (12), T3 (30), T2pub (30) in `path_eval/meas` where the full set is there (a family without it is written as not measured) |

Then start = `dopt_b1_9b/merged_rs1k2g17`, START_NAME `rs1k2g17`. A failed conversion or merge of a chosen checkpoint
ends the stage (rc 5); it does not fall back.

Run on stored files (login node, scratch directory, removed): the rule on t4d1c step 38's table and rs1k2's episodes
gives "T4 (b) +0.0231 (not below 0); think-budget rate T4 0.059, T1pub 0.018, T3 0.088; not measured: T2pub"; the
decide script today gives the fallback with reason "t4d1p/DONE is missing", a START.env that sources, and the three
rs1k2 reference folders (12 / 30 / 30 files). The checkpoint branch (conversion, merge, SHA1SUMS) is the code of
`decide_start_t4d1p.sh`, which wrote `merged_rs1k2g17` at 14:38; here the merge goes to a temporary directory first.

### 15.2 Evaluation, 98g (output `dopt_b1_9b/rs1k3_eval`)

The 98b form: the checkpoint rs1k3 stops at, merged on its start in the node's `/tmp`, held-out T1pub (4 x 3), T4
v4.2 (10 x 3), T3 (10 x 3), B 40, `measure_orch_rs1.sh`, readouts as 98b, Drive
`orchard/project/dopt_b1_9b/rs1k3_eval`, chain USR1 -> rc 75 with resume, `rs1k3_eval/STOP`.
- Main tables = against the actual start, named in `START_USED.env` (REF_NAME, START_REF_<F>): t4d1p's T4 episodes
  from 98d (`t4d1p_eval/meas`), T1pub and T3 from 98e (`path_eval/meas`); on the fallback rs1k2 step 17's from
  `rs1k2_eval/meas`. Tables `pair3_rs1k3_vs_<start>_<F>`; the stage's reading is `pair3_rs1k3_vs_<start>_T1pub`, part
  (a). A family whose folder lacks the full set gets no line in START.env and is measured on the start by 98g itself
  (the 98b form's own provision, `rs1k3_eval/meas_start`).
- Second tables = against cs3 (`REF_cs3_rs1k3.env`): `pair3_rs1k3_vs_cs3_<F>`.

### 15.3 Expected times (EST)

t4d1p: update 33 at 19:21, about 8 min an update, first progress decision at update 36 about 19:45. If it stops
there: 98d about 1 h (to about 20:50), 98e about 2 h (to about 22:50), 98f from about 22:50 (start rule with merge
and SHA1SUMS about 4 min), about 27 min an update as rs1k2, first progress decision at update 18 about 07:00 on
12-16, the chain boundary (job 186350's limit about 12:25) crossed by resume if it runs on; 98g about 75 min after
98f stops (about 40 min more if a start family has to be measured).

## 16. Stages 98h / 98i: path stage 5 = imp1, circuits after feasibility (orders of 12-16 00:30, 00:36, 01:40, 05:40, 07:45)

Installed 12-16 10:00 EST behind 98g (98g not yet started; rs1k3 at 21 batches, progress rule "continue" at 09:49).
Chain order from here: 98f_rs1k3 98g_evalrs1k3 98h_imp1 98i_evalimp1 99_evalrs1k. No `.failed` in `stages/`;
install_p6.sh's snapshot of every existing stage / prep / impl_rs1k file is unchanged.

### 16.1 Files (Orchard, md5)

| file | md5 |
|---|---|
| `dopt_sft/stages/98h_imp1_9b.sh` | 5bb07e0d12a1bbd13fbdf2b3d07d960e |
| `dopt_sft/stages/98i_evalimp1_9b.sh` | 55fd005333ac9b11675a7e8f90efd235 |
| `dopt_b1_9b/imp1_prep/decide_start_imp1.sh` | 22c97585be5b8fca91ee9cbffe04b1e2 |
| `dopt_b1_9b/imp1_prep/start_rule_imp1.py` | 58fa836cea07ae27c4356c184eb397c9 |
| `dopt_b1_9b/imp1_prep/eval_imp1.sh` | d1f0ad11c79f2790523474de25e724ff |
| `dopt_b1_9b/imp1_prep/readouts_imp1.sh` | acc7e8610269fd9d4365d31d66cbea44 |
| `dopt_b1_9b/imp1_prep/SPEC.env` (with POOL_SHA1) | 6ae8428a86fd106e48fd74d9c68a446c |
| `dopt_b1_9b/imp1_prep/MD5SUMS_stage_i5` / `MD5SUMS_evali5` | 04dc8eb24ec4cca17764100aa7089c85 / b5fd60323109369140b557d51347ce6f |
| `dopt_b1_9b/impl_imp1/MD5SUMS` (22 files) | 063ab46a2f92137abff2bca872067c6b |
| `impl_imp1/dopt_rl/reward.py` / `lsearch.py` / `harness_worker.py` | f9a52ec7… / 346b5d50… / f185a9c8… |
| `impl_imp1/dopt_rl/agent_loop.py` / `adv.py` / `trainer.py` / `pool.py` | 52cbe535… / 28d8649d… / 2975b94c… / 1eacb1bf… |
| `impl_imp1/configs/b1_9b.yaml` / `s_table_imp1.json` | e27a9e6a… / 1ca7e2f1b44620b01b4d98f03ffc7173 |
| `dopt_b1_9b/pool_imp1b/pool.jsonl` (4,056 prefixes, sha1 a300dc8f…) | 58f85d3f696e4aec03aa48d923f147fb |

The earlier `imp1_prep/SPEC.env` (00:30 version with T2pub) is kept as `SPEC.env.v0_0030`.

### 16.2 Where the definition is implemented

- Reward: `reward.py` `reward_lsv1` (registry name `lsv1`): r = H(c_after, d_after) − H(c_before, d_before), −0.1 on
  invalid rows. `lsearch.py`: `first_feasible` (d0), `value` (L(d), cache then `DOPT_LS_SEED`, else the search),
  `V` = max(0, L(d) − L(d0)) / s, `w_call` = 0.3 + 0.7(41 − c)/40, `H` = w_call · V. `harness_worker.py` op_step
  records incumbent and absolute calls before and after each reply.
- gamma: `configs/b1_9b.yaml` `data.dopt_cell_gamma: {T1pub: {improve: 1.0}}` → `pool.py` stamps `info["gamma"]` →
  `agent_loop.py` session returns; `trainer.py` `_group_stats` per-row gamma → `adv.py` `_gam` in both estimators'
  reward-to-go and the sampler's group statistics.
- Start rule: `imp1_prep/decide_start_imp1.sh` + `start_rule_imp1.py` (rs1k3 stop checkpoint merged on merged_t4d1pg36
  if rs1k3 ended by its progress rule, 98g completed, rs1k3's T1pub (a) vs its start ≥ 0 and no 98g held-out
  think-budget rate above .15; else merged_t4d1pg36). Writes START_USED, START_RULE.json, LOG.
- 98i: T1pub raw S_40 (b) vs the actual start with (a) beside it, paired per circuit and seed, se over circuits and
  over seeds, no local search; T2pub / T3 / T4 raw; each family also against cs3.

### 16.3 Pool `pool_imp1b` (cells and circuits)

| cell | source | entries |
|---|---|---|
| T1pub improve | pool2 (lab27 s1/s2) 194 + drc seed3-8 158 | 352 |
| T1pub improve | Flash continuations that restore | 2,505 |
| T1pub repair | pool_rs1 503 + initial 9 | 512 |
| T3 repair | pool_rs1 186 + initial 146 | 332 |
| T4 repair | pool_rs1 317 + initial 38 | 355 |

T1pub improve per circuit: Leung_DFCFC2 928, Ramos_PFC 809, Leung_NMCF 510, HoiLee_AFFC 252, Alfio_RAFFC 143,
Leung_DFCFC1 128, Leung_NMCNR 87 (Qu2017_AZC and Yan_AZ have no feasible start in any source). T1pub repair: 9
circuits (21-81 each); T3 146 problems; T4 38 problems.

drc: 54 episodes re-solved call by call; 7 reach a feasible design and give the 158 entries (DFCFC2 104, NMCF 28,
Ramos_PFC 26); verified against the problem records they ran on (`imp1_prep/drc_problems.jsonl`, spec equal to the
T1pub train file; the scoring-only fields witnesses_private / ordinary_rule / better_previous differ).
`pool_imp1b/lsearch_seed`: 36 finished local searches (pool starts' d0 and incumbents); the rest run in the stage.

### 16.4 s table (`s_table_imp1.json`)

Median positive first-feasible objective per circuit over 72 episodes (pool2's 18 + drc's 54): HoiLee_AFFC 2846.84,
Leung_DFCFC1 242.47, Leung_DFCFC2 1299.91, Leung_NMCF 391.03, Leung_NMCNR 1428.88, Ramos_PFC 298.90. Alfio_RAFFC,
Qu2017_AZC, Yan_AZ: none (d0's objective is used).

### 16.5 Cost

Local search, measured on Ramos_PFC: 20 ngspice calls (the cap) in 979-1004 s wall, 46-48 s a call on the chain node
under rs1k3's load (6 searches in parallel); 01:28 measurement 665-707 s solve for 20 calls. Expected per update:
about 30 min rollout (rs1k3's rate) plus about 250 searches (d0 of new starts, each new incumbent) spread over the 48
harness workers, about 75-120 min an update; first progress decision at update 18, crossing chain jobs by resume.

### 16.6 drc shards excluded (coordinator 12-16 09:40)

The drc episodes come from a drc merge of t4d1pg36 that behaves unlike the Orchard checkpoint, so they are not samples
of the stage's start policy. New files, built 10:0x; pool_imp1b, impl_imp1 and imp1_prep are untouched:

| file | md5 |
|---|---|
| `pool_imp1c/pool.jsonl` (3,898 prefixes, sha1 4a483e4c…, 36 seed searches) | 1160bbb6d868359ae1adc1dd9d10892d |
| `impl_imp1c/MD5SUMS` (impl_imp1 with the pool2-only s table) | 049bde33633c7c0464d7fc5679e0ce2b |
| `imp1c_prep/s_table.json` = `impl_imp1c/configs/s_table_imp1.json` | b4ba13e3df501faa969196e9d6ed49e9 |
| `imp1c_prep/SPEC.env` (no drc source, POOL_SHA1 4a483e4c…) | a600ea7837f0b8141756a65ce400e5fb |
| `imp1c_prep/MD5SUMS_stage_i5` (start-rule files copied unchanged) | 8c3c341a7ef534e85ae7bc295007bf4a |
| `imp1c_prep/98h_imp1_9b.sh` (replacement 98h: IMPL / POOL / I5 / POOL_DREL to the c files) | cecab76a563cc16190f8c3107b94bd0f |

Pool without drc: T1pub improve 2,699 (pool2 194 + Flash 2,505), T1pub repair 512, T3 repair 332, T4 repair 355.
T1pub improve per circuit: DFCFC2 824, Ramos_PFC 783, NMCF 482, HoiLee_AFFC 252, Alfio_RAFFC 143, DFCFC1 128,
NMCNR 87. Repair cells as in 16.3.

s from pool2's 18 episodes only: DFCFC2 1063.76 (2 values; was 1299.91 from 7), NMCF 385.42 (2; was 391.03 from 3),
Ramos_PFC 343.54 (2; was 298.90 from 3); HoiLee_AFFC 2846.84, DFCFC1 242.47, NMCNR 1428.88 unchanged; Alfio_RAFFC,
Qu2017_AZC, Yan_AZ none. 98i is unchanged (it reads harness_rs1 and imp1_prep's evaluation files only).

Installed 12-16 10:04:27 EST on the coordinator's yes, before 98g started (dopt_sft/LOG.txt: last stage START is
98f): `stages/98h_imp1_9b.sh` replaced by temp name + mv with `imp1c_prep/98h_imp1_9b.sh`, now md5
cecab76a563cc16190f8c3107b94bd0f (IMPL impl_imp1c, POOL pool_imp1c, I5 imp1c_prep). `stages/98i_evalimp1_9b.sh` stays
as installed (55fd005333ac9b11675a7e8f90efd235): it and imp1_prep/eval_imp1.sh read neither a pool nor an impl. No
`.failed` or temp file in `stages/`.

## 17. imp1 update 1: phase times and the local-search tail (coordinator 12-16 15:50)

Read from `imp1/logs/train_gpg.log` (step:1 line), `imp1/rollouts_gpg/step00001` (512 session logs) and
`imp1/lsearch_cache` (reader `dopt_b1_9b/imp1_u1/u1_times.py`). Start rs1k3g26 (rule: checkpoint), gpg from 14:19:30.

| phase | imp1 update 1 | floor: rs1k3, same harness and draw size, median of 26 |
|---|---|---|
| generation (incl. every op_step: solver + reward) | 4,912 s | 781 s |
| ref log-prob | 374 s (first update: fsdp first forward 196 s) | 176 s |
| optimizer (update_actor) | 841 s | 821 s |
| weights + checkpoint | 35 s | about 35 s |
| step | 6,208 s | 1,837 s |

- Local searches: 199 run in update 1 (median 20 calls, 431 s wall, max 617 s, 21.5 s a call), 23.8 search-hours.
  71 of them (8.5 h) on designs known before the update (L(d0) and the start incumbent of a pool start), 128 (15.3 h)
  on incumbents the policy reached. Cache hits: 15 of the 36 seeded searches were starts drawn in update 1; no hit
  count is logged (lsearch.STATS stays in the worker processes).
- Concurrency: 40-50 searches at once from 14:40 to 15:10, then a tail of 1-9 from 15:20 to 15:47.
- Longest session: 4,901 s (several sessions ended together at 15:47, T3 and T4 repair among them: they need no search).
  Each of the 48 harness processes serves about 11 sessions one op at a time, so a 7-minute search inside op_step
  holds every other session bound to that process.
- Other CPU scoring (rs1k reward, fit and render) is inside the same 781 s floor; the optimizer is at its floor.

### 17.1 Fix

Not re-read between updates: the harness processes and agent-loop actors are long-lived and import dopt_rl once,
so a code change needs one stop at an update boundary, a new impl directory and resume from the last checkpoint.

1. Data, no restart (not installed: writing into the running stage's cache was refused by this session's permission
   check): the 647 pool-start designs not yet searched (L(d0) and start incumbents of pool_imp1c, ordered by how many
   starts use them; the rows of `imp1_prep/seed_in_a.jsonl` not yet in either cache) run by `dopt_rl.lsearch` with the run's cache `imp1/lsearch_cache`, 16
   workers, nice 19, through the module's own lock protocol (temp name + rename; identical values). Cost about
   77 CPU-hours, about 5 h of 16 spare CPUs. Removes about a third of the search work of each update.
2. Code (impl_imp1d, restart): searches leave op_step. op_step records (d0, incumbent before, incumbent after, calls)
   and starts each missing search in a detached `dopt_rl.lsearch` process, capped node-wide by slot lock files;
   the agent loop awaits the cache files with asyncio before op_end, which then computes the lsv1 rewards from the
   cache. Same reward, same cache keys. Optionally each search evaluates its menu in batches of up to 4 in the same
   permutation order, keeping only evaluations up to the first improvement (identical result, about 1.5 extra
   calls an improvement). Expected generation about 25-35 min (generation floor 13 min, about 15 search-hours over
   about 40 slots overlapping it, a tail of one search), step about 45-50 min against 103.

## 18. imp1d: searches out of the harness step, precompute, resume stage (coordinator 12-16 16:40)

### 18.1 impl_imp1d (installed `dopt_b1_9b/impl_imp1d`, MD5SUMS md5 bbf064091785f833a7291771cbe17910)

Copy of impl_imp1c; four files changed, everything else byte-identical (`diff -rq`).

| file | md5 | change |
|---|---|---|
| dopt_rl/lsearch.py | 382807e5d03cc17c89c947b5d1d430e4 | DOPT_LS_SEED may list several read-only caches; `lookup`, `requests_for(ep, nodes)` (the searches V needs that no cache holds, same cache keys), `spawn(req)` (own process, `python -m dopt_rl.lsearch --one REQ`), `--one` (holds one of DOPT_LS_SLOTS node-local fcntl slots, runs `value()` with the stored Result of the design: same lock, record and key; writes `<out>.fail` if it raises) |
| dopt_rl/harness_worker.py | 4c6f5374feffb219f84c98dad7a5346a | with DOPT_LS_ASYNC=1, an lsv1 decision whose V needs a missing search spawns it and returns r 0 (u is 0 on a valid lsv1 row) with `pending` and the row index; the Step is kept; new op `rewards {key, idx}` scores the kept Steps with the same reward function from the cache. Invalid rows and every other reward are scored in op_step as before; a spawn error falls back to scoring in op_step |
| dopt_rl/agent_loop.py | 70147effa683c0f9c5f597194bffa103 | after the session's last decision, awaits the pending cache files with `asyncio.sleep(5)` polling (the harness process serves other sessions meanwhile; at most DOPT_LS_WAIT_S 3600 s; a `.fail` ends the wait), then `rewards`, then the session returns and `end` as before |
| configs/b1_9b.yaml | 527aba4e6890acef5bc20d705694b4a8 | ray env_vars: DOPT_LS_SEED = pool_imp1c/lsearch_seed + imp1d_prep/lsearch_cache; DOPT_LS_ASYNC 1; DOPT_LS_SLOTS 48 (= 16 agent-loop workers x 3 harness processes: at most as many searches at once as update 1 could run); DOPT_LS_SPAWN_LOG imp1/logs/lsearch_spawn.log |

Unchanged: the reward (lsv1 = H(after) - H(before) evaluated by the same function on the same Step; it reads only
d0 = first feasible node, which later decisions do not change), the search, its cache keys and records, the draw,
pool, KL, lr, estimator, progress rule, launcher `scripts/b1_stage_9b.sh` (md5 463a56e7769f8b0da6f3cf47c769783e).

Build check (`imp1d_prep/build/chk/check_one.py`, one chain-node CPU, nice 19, 16:39-16:49): a pool start of
T1pub_Alfio_RAFFC restored as the harness restores it; `requests_for` gave the cache path the run cache already holds
(same key); `spawn` -> `--one` into an empty scratch cache ran 571 s, rc 0, and its record equals the run cache's
(best 1946.430815002733, calls, path, stop, best design). The spawn directory was moved to `imp1/lsearch_spawn`
afterwards (lsearch.py above).

Batch-of-4 evaluation: left out. It can return the same design only by discarding the evaluations after the first
improvement, which are still solver calls, and the searches are CPU-bound with up to 48 running on 64 CPUs, so
batching buys no wall time.

### 18.2 Precompute

`imp1d_prep/up/pre_run.sh`: 628 searches (rows of `imp1_prep/seed_in_a.jsonl` in none of imp1/lsearch_cache,
pool_imp1c/lsearch_seed, imp1d_prep/lsearch_cache; 145 of them L(d0); most-used starts first), `dopt_rl.lsearch`
of impl_imp1 (lsearch.py md5 346b5d50… = impl_imp1c's), 12 workers, nice 19, `srun --overlap --jobid 187461 -c 12`,
started 16:32:51, into `imp1d_prep/lsearch_cache`; log `imp1d_prep/pre_run.log`, `pre_run.ok` on rc 0. The resume
reads it through DOPT_LS_SEED at every lookup, so searches that land after the restart are still used. At 16:49,
12 searches were done (node load about 133; at nice 19 the workers yield to the stage, about 0.75 searches a
minute, so the full set takes about 14 h at this load).

### 18.3 Stage order in `dopt_sft/stages` (chain_v3 runs `ls *.sh | sort`)

| stage | md5 | state |
|---|---|---|
| 98h_imp1_9b.sh | cecab76a563cc16190f8c3107b94bd0f | running (job 187461) |
| 98h_imp1d_9b.sh | 14cab7a63f97f876f4ce0f60054990e4 | new, installed 16:4x by temp name + mv |
| 98i_evalimp1_9b.sh | 55fd005333ac9b11675a7e8f90efd235 | unchanged, not moved ('_' sorts before 'd', so 98h_imp1d sorts before 98i) |

98h_imp1d_9b = 98h_imp1_9b's body with IMPL=impl_imp1d, ME=98h_imp1d_9b and a prologue: runs only after
`stages/98h_imp1_9b.done`; if `imp1/DONE` and `imp1/STOP_REQUEST` are both present it moves them to
`DONE.98h_imp1` / `STOP_REQUEST.98h_imp1`, appends to imp1/LOG.txt that 98h ended by STOP_REQUEST for the impl
change (not by the progress rule), and resumes; DONE without STOP_REQUEST (a real rule stop): exit 0; it requires
START.env, START_USED.sha1 (sha1 compared as in 98h) and a checkpoint, so the start rule and adv_scale seeding never
rerun. Same RUN, POOL, START_MODEL (KL reference), LoRA + Adam + sampler from `ckpt_gpg` (veRL resume_mode auto,
launcher line 40), same progress.jsonl and window 6.

### 18.4 Stop path (impl_imp1c `scripts/b1_stage_9b.sh`, the launcher 98h runs)

- Lines 205-215: a 30 s loop; every 20th tick (10 min) it runs progress_rule.py and, on rc 10 OR `$RUN/STOP_REQUEST`,
  line 212: `stop_trainer; touch $RUN/DONE; log "B1 finished by the progress rule"; exit 0`.
- Lines 166-169 `stop_trainer`: TERM to the trainer process group, 30 s, KILL. Not tied to an update boundary: it
  stops whatever the trainer is doing; the last completed update's checkpoint stays (save_freq 1).
- 98h (lines 161-184) passes the launcher's rc 0 through; chain_v3 then writes `98h_imp1_9b.done`.
- Readers of DONE: launcher line 74 and 98h line 58 (exit 0), 98i line 26 and eval_imp1.sh line 39 (start the
  held-out evaluation). progress_rule.py reads only progress.jsonl (one record per finished update; a killed update
  writes none).

So the launcher's stop path leaves the checkpoint resumable but writes the same DONE and log line as a progress-rule
end, and stops mid-update. Mechanism proposed instead (not yet done): touch `imp1/STOP_REQUEST` right after update
2's checkpoint lands (latest_checkpointed_iteration 2), so the stop falls at most 10 min into update 3's rollout,
before its advantage scale and progress record are written; 98h exits 0; the chain's next stage is 98h_imp1d, which
moves DONE aside before 98i can run and resumes from step 2.

### 18.5 Expected time per update

Generation floor about 13-15 min (rs1k3 median 781 s; sessions no longer blocked behind a search); searches of an
update about 128 new-incumbent searches x 431 s = 15 search-hours on 48 slots, overlapping generation, plus the tail
of searches started by last decisions (one search, about 7-10 min); pool-start and d0 searches come from the
precompute as it lands. Generation about 25-35 min, ref + update_actor + weights + checkpoint about 18 min: about
45-55 min per update against 103 in update 1.

### 18.6 Stop and resume (coordinator 12-16 18:35: stop after update 3's checkpoint)

- Watcher `imp1d_prep/watch/stop_watch.sh` (chain node, `srun --overlap`, nice 19): touched `imp1/STOP_REQUEST`
  at 19:02:48, 18 s after `latest_checkpointed_iteration` became 3 (19:02:30).
- Launcher 19:09:10 "STOP: ... (STOP_REQUEST file); stopping phase gpg at step 3"; 19:09:40 DONE; chain 19:09:59
  "stage 98h_imp1_9b END rc=0", "stage 98h_imp1d_9b START" (about 6.5 min of update 4's first rollout lost).
- 98h_imp1d 19:09:59: DONE and STOP_REQUEST moved to `*.98h_imp1`; imp1/LOG.txt "98h_imp1_9b ended by STOP_REQUEST
  for the impl change (not by the progress rule); resumed by 98h_imp1d_9b with impl_imp1d from step 3".
- 19:10:26 "phase gpg START (resume from step 3)", adv_scale.json steps 3 (unchanged by the lost rollout); 19:16:48
  the trainer loaded LoRA, optimizer, rng and lr scheduler from `ckpt_gpg/global_step_3`.
- progress.jsonl continues: steps 1 2 3 4 (mode gpg_mix1_advc); checkpoint 4 at 20:18:26.

### 18.7 Update 4 (first update on impl_imp1d) against update 1

| phase | update 1 (impl_imp1c) | update 4 (impl_imp1d) |
|---|---|---|
| gen | 4,912 s | 2,229 s |
| ref | 374 s (fsdp first forward 196 s) | 427 s (fsdp first forward 224 s, again a trainer start) |
| update_actor | 841 s (753 trained rows, 11.8 M tokens) | 961 s (822 trained rows, 13.5 M tokens) |
| update_weights | 18 s | 16 s |
| save_checkpoint | 17 s | 13 s |
| step | 6,208 s | 3,686 s |

Rows 1,004, response 2,679 tokens, prompt 13,622. Searches spawned in update 4: 88, none failed (no `.fail`);
the rest came from the run cache and the precompute (208 of 628 done at 20:19). Stage start to checkpoint 4:
68 min (19:10:26 to 20:18:26), including about 6 min of trainer start. Without the first-forward cost of a
restart an update is about 58 min (the 45-55 min estimate of 18.5 was low by the ref and update_actor growth).

## 19. imp1 reward readout, updates 1-6 (coordinator 12-16 22:45)

Read only. `dopt_b1_9b/imp1_rdo/readout.py` (md5 df7516706dbb85f7f12d3d8845e6c4bd; repo copy `up_p6/imp1_rdo/`), run
detached on the chain node (`srun --overlap --jobid 187461`, nice 19, 23:57-23:59, `readout.ok`); output
`readout.json` (md5 1a71157a6461661de8227862ebf1064d), tables `readout.md`.

How the counts are made:
- The trainer keeps only the latest update's rollout batch (`rollout_cache/gpg_step7.pt`), so the per-row reward r
  of updates 1-6 is recomputed from the session logs `rollouts_gpg/stepNNNNN/<uid>__s<k>.jsonl` with the stage's
  own functions: the episode is restored from the log before and after each of the session's decisions
  (`Episode.from_log`, resolve=False, no solver call) and the Step is built as `harness_worker.op_step` builds it;
  lsv1 reads the local-search cache only (every row found its searches cached; no search was run).
- A row = one learner decision (one training row). r excludes the validity term u (-0.1 on an invalid row).
  Session return = sum of r (gamma 1 in the improve cell; the repair cell's rows are scored by rs1k).
- Cell = phase of the drawn start: the pool entry's phase for pool starts (it agrees with the restored state in
  every session), the restored state for learner end-state starts (incumbent held = after feasibility).
  Sessions: improve 1,228 from pool starts + 860 from learner end states; repair 224 + 160.
- Update 4: the session files of the stopped run's lost rollout (written before 19:10:26) are left out.
- Edits: the new design against its parent's design; "changed an M" = a changed `*_M_*` parameter (integer
  multiplier); "changed >= 2 params" = BUNDLE or any multi-parameter edit; relative change of the largest edit =
  max over changed parameters of |new - old| / |old|.
- Prefix groups: the 4 sibling sessions of one draw (one uid); identical = equal session returns.
- Searches: distinct cache records the update's rows read (L(d0) only where a node other than d0 is valued),
  by where the record was: written by the run during the update (between the previous and this update's
  progress record), in the run cache from an earlier update, the pool build's `lsearch_seed`, or the precompute.

#### T1pub after feasibility (lsv1): reward per row

| update | rows | nonzero r | mean r | q25 | median | q75 | invalid rows | V(after) > V(before) |
|---|---|---|---|---|---|---|---|---|
| 1 | 698 | 65.8% | 0.0361 | -0.0040 | 0 | 0 | 0.6% | 24.4% |
| 2 | 708 | 63.1% | 0.0255 | -0.0046 | 0 | 0 | 0.1% | 20.8% |
| 3 | 701 | 74.2% | 0.0364 | -0.0058 | -0.0001 | 0 | 0.3% | 25.2% |
| 4 | 700 | 74.3% | 0.0209 | -0.0107 | -0.0007 | 0 | 0.0% | 23.0% |
| 5 | 701 | 73.8% | 0.0346 | -0.0100 | -0.0012 | 0 | 1.0% | 23.3% |
| 6 | 698 | 78.1% | 0.0315 | -0.0066 | -0.0020 | 0 | 0.3% | 24.6% |

#### T1pub after feasibility (lsv1): edits

| update | rows r > 0 | changed an M | changed >= 2 params | median rel. change of largest edit | all rows | changed an M | changed >= 2 params | median rel. change of largest edit | no executed edit (all rows) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 160 | 9.4% | 20.6% | 0.250 | 698 | 21.9% | 35.1% | 0.333 | 0.9% |
| 2 | 146 | 13.0% | 32.2% | 0.200 | 708 | 19.9% | 36.9% | 0.300 | 2.0% |
| 3 | 162 | 7.4% | 30.2% | 0.236 | 701 | 17.5% | 36.7% | 0.300 | 1.0% |
| 4 | 150 | 20.7% | 30.7% | 0.200 | 700 | 23.4% | 35.4% | 0.300 | 0.6% |
| 5 | 150 | 14.0% | 21.3% | 0.211 | 701 | 17.3% | 27.0% | 0.333 | 1.9% |
| 6 | 164 | 7.9% | 21.3% | 0.200 | 698 | 20.2% | 35.5% | 0.333 | 0.6% |

#### T1pub after feasibility (lsv1): prefix groups

| update | groups | with 4 sessions | 4 identical session returns | share |
|---|---|---|---|---|
| 1 | 87 | 87 | 25 | 28.7% |
| 2 | 87 | 87 | 28 | 32.2% |
| 3 | 87 | 87 | 20 | 23.0% |
| 4 | 87 | 87 | 18 | 20.7% |
| 5 | 87 | 87 | 24 | 27.6% |
| 6 | 87 | 87 | 23 | 26.4% |

#### T1pub repair (rs1k, reference): reward per row

| update | rows | nonzero r | mean r | q25 | median | q75 | invalid rows |
|---|---|---|---|---|---|---|---|
| 1 | 114 | 44.7% | 0.2227 | 0 | 0 | 0.1261 | 0.9% |
| 2 | 124 | 43.5% | 0.3100 | 0 | 0 | 0.1036 | 0.0% |
| 3 | 129 | 35.7% | 0.1524 | 0 | 0 | 0.0867 | 0.0% |
| 4 | 123 | 50.4% | 0.3063 | 0 | 0.0005 | 0.1254 | 1.6% |
| 5 | 116 | 32.8% | 0.2481 | 0 | 0 | 0.0985 | 0.9% |
| 6 | 128 | 35.2% | 0.1097 | 0 | 0 | 0.0474 | 0.0% |

#### T1pub repair (rs1k, reference): edits

| update | rows r > 0 | changed an M | changed >= 2 params | median rel. change of largest edit | all rows | changed an M | changed >= 2 params | median rel. change of largest edit | no executed edit (all rows) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 51 | 23.5% | 52.9% | 0.750 | 114 | 23.7% | 54.4% | 0.667 | 5.3% |
| 2 | 54 | 35.2% | 57.4% | 1.000 | 124 | 28.2% | 58.1% | 1.000 | 0.0% |
| 3 | 46 | 41.3% | 67.4% | 1.450 | 129 | 43.4% | 61.2% | 1.000 | 2.3% |
| 4 | 62 | 33.9% | 56.5% | 0.850 | 123 | 34.1% | 54.5% | 1.000 | 2.4% |
| 5 | 38 | 42.1% | 65.8% | 0.708 | 116 | 43.1% | 62.1% | 1.000 | 3.4% |
| 6 | 45 | 60.0% | 73.3% | 2.125 | 128 | 52.3% | 72.7% | 2.125 | 0.0% |

#### T1pub repair (rs1k, reference): prefix groups

| update | groups | with 4 sessions | 4 identical session returns | share |
|---|---|---|---|---|
| 1 | 16 | 16 | 5 | 31.2% |
| 2 | 16 | 16 | 4 | 25.0% |
| 3 | 16 | 16 | 2 | 12.5% |
| 4 | 16 | 16 | 2 | 12.5% |
| 5 | 16 | 16 | 6 | 37.5% |
| 6 | 16 | 16 | 2 | 12.5% |

#### T1pub after feasibility: local searches read by the update's rows

| update | distinct searches | run during the update | in the run cache from an earlier update | pool build seed | precompute | after the update's rollout |
|---|---|---|---|---|---|---|
| 1 | 222 | 199 | 0 | 23 | 0 | 0 |
| 2 | 209 | 149 | 40 | 20 | 0 | 0 |
| 3 | 208 | 136 | 56 | 16 | 0 | 0 |
| 4 | 190 | 88 | 72 | 20 | 10 | 0 |
| 5 | 207 | 109 | 71 | 17 | 10 | 0 |
| 6 | 181 | 81 | 79 | 14 | 7 | 0 |


## 20. Stages 98j / 98k: path stage 6 = pkb1, pass@K basin-jump RL (coordinator 12-17 00:30, 02:30, 08:30)

Spec: `analysis/training_path_20261215/STAGE6_GEMINI.md` with the amendments of PATH.md block "Stage 6 (pkb1), settled
12-17 00:30". Installed files are copied in `up_p7/` (`orchard/impl_pkb1`, `orchard/prep` = `dopt_b1_9b/pkb1_prep`,
`orchard/stages`, `orchard/kit_t3`, `drc/collect3_pkb1.sh`).

### State at 10:15 12-17

- 98i ended 09:10 (`98i_evalimp1_9b.done`). 98j started 09:10 and waited for the pool. The pool was placed at 10:08:49,
  98j's start rule ran at 10:09, and training began at 10:12:13 (job 187461, resume from step 0).
- Start: `imp1g17`, the rule's checkpoint case. imp1 step 17 was merged on merged_rs1k3g26 into
  `dopt_b1_9b/merged_imp1g17` (+ SHA1SUMS); the adapter is 98i's `adapter_step17`, sha1 1e0c1f43b875.
- Variant **A** (T4 lead), with the shift **T3|improve +4** taken from the lead cell. `pkb1/START_RULE.json` reads
  98i's tables:

| quantity | mean | se (problems) | condition |
|---|---|---|---|
| T1pub (b) vs rs1k3g26 | +0.0063 | 0.0076 | not < 0 (start = checkpoint); < 1 se |
| T4 total vs rs1k3g26 | -0.0315 | 0.0207 | not < -2 se (start = checkpoint); < -1 se -> variant A |
| T1pub (a) vs rs1k3g26 | +0.0588 | 0.0487 | no T1pub|repair shift |
| T3 total vs rs1k3g26 | -0.0151 | 0.0135 | < -1 se -> T3|improve 8 -> 12 |
| T2pub total vs t4d1pg36 | +0.0265 | 0.0190 | no T2pub shift |
| think-budget rate | T1pub .025, T4 .082, T3 .070, T2pub .003 | | none above .15 |

### Stage order (Orchard `dopt_sft/stages`)

`98h_imp1d_9b` (done) -> `98i_evalimp1_9b` (done 09:10) -> **`98j_pkb1_9b`** (running) -> **`98k_evalpkb1_9b`** ->
`99_evalrs1k_9b`. Every file was installed by temp name + mv, with no CR. 98j was replaced once before it started (08:30
order): it now waits for `pkb1_prep/SPEC.env`, which is written only after the pool is copied and checked file by file,
and the wait is resumable on USR1.

### md5

| file | md5 |
|---|---|
| stages/98j_pkb1_9b.sh | 2a213e3558f854762df1457d2b34bbba |
| stages/98k_evalpkb1_9b.sh | d6682768366d60f62fcf6960b96a65f6 |
| impl_pkb1/MD5SUMS (28 files, checked by 98j) | 3020b6cf4142bd12227b497534728e50 |
| impl_pkb1/dopt_rl/pkval.py | adca29e1b40ee14099381655108d6a43 |
| impl_pkb1/dopt_rl/t3val.py | f05c6931b7cb8a52f174eea35b9a5d6e |
| impl_pkb1/dopt_rl/adv.py | 39a8bddd59b05507c584be58ed3c7a0f |
| impl_pkb1/dopt_rl/trainer.py | 772e47a4a4fa51e9d07bccf455d8e935 |
| impl_pkb1/dopt_rl/pool.py | 6901f44c3ac41d769dd9bcdea2c2c758 |
| impl_pkb1/configs/b1_9b_pkb1.yaml | 5b20410bc35d8f2d639346357462fa49 |
| pkb1_prep/MD5SUMS_stage_pkb1 (start rule, decide, node steps, SPEC template, new boards, build_t4new.py) | 2aa7545b09f65fb072890d9d7ddf8564 |
| pkb1_prep/MD5SUMS_evalpkb1 (eval_pkb1.sh, readouts_pkb1.sh) | 787b4f4d073f01c6b8482f063afd44ce |
| pkb1_prep/kit_t3/KIT_T3.md5 (fin_t3.py 2168cf18, fin_t3f.py 552f88fe; fin_bundle/harness -> harness_rs1) | 681e8af819d92dfe0827e15ae5c4b7af |
| pkb1_prep/data/T4_new40_train.jsonl | 5b2682d1e2e7dd2392465de33b139d65 |
| pool_pkb1/pool.jsonl (sha1 fa743a4e388970f1e2cc22864d4a58274fd4f359) | 5c3b96e0538e2dcc01e40e896a90cb1b |

On the chain node, the impl, the T4 kit and the T3 kit import under the bundle python, and dopt_rl.adv / pool import
under the verl python (`pkb1_work/import_check.sh`, IMPORTS_OK).

### New T4 training boards (amendment 1)

There are 40 boards: the 44 unused train-group boards minus `0001` and `0008` (chk_verdict), and minus `0087` (-1.67 K)
and `0040` (-4.10 K), excluded by the no-hardware proximity rule that excluded `0048` / `0070`. That gives 35 headroom
and 5 repair boards (0028, 0052, 0054, 0074, 0096).

The records were built on drc by `build_t4new.py`. reading0 is rev2 design #0 solved with `load_env(...).solver`. The
same rule reproduces the stored reading0 and solver fields of all 50 v4.2 train boards to 1e-9. `witnesses_private`
holds `ordinary` only: these boards carry no `better` label, and RL never reads it.

### drc collection (amendment 2)

- **Model.** Orchard's chain was merged on drc as bare Qwen3.5-9B c2022362 + lab27s8 + rs1k2g17 + t4d1pg36 + rs1k3g26.
  All 4 shards and the index are sha1-equal to Orchard's merged_rs1k3g26.SHA1SUMS (`MERGE_OK` 00:28:24) before any
  episode.
- **T1pub stack.** drc's MD5SUMS_stack predates a path patch. The drc stack equals Orchard's T1PUB_STACK.md5 once the
  host paths are mapped (`stack_check.sh`); the ngspice binary is identical.
- **Hardware.** GPU 4 ran alone from 00:36 to 02:31. From 02:38, GPU 4 and GPUs 0-3 ran together. GPUs 0-3 are 20 GB
  RTX 4000 Ada cards, so they run one TP-4 server; one 9B server per card leaves no KV memory. Episodes resumed from
  their per-decision partial logs.
- **Snapshot (08:29, 08:30 order).** Finished episodes plus partial logs cut at their last complete line:

| family | finished episodes | partial snapshots | decisions in the partials |
|---|---|---|---|
| T1pub (9 circuits x 4 seeds) | 35 | 1 | 35 |
| T4 (40 new x 2, 48 v4.2 x 1) | 40 | 56 | 1,469 |
| T3 (50 x 2) | 30 | 60 | 1,014 |

The collection was then stopped; drc GPUs 0-4 are free.

### pool_pkb1 (10,758 prefixes)

- Sources: `pool_t4d1` (T4 improve and repair, 3,177), `pool_imp1c` (T1pub improve and repair, T3 repair, 3,543), and
  `pool_new` (6,347 taken).
- `pool_new` is imp1's builder on the snapshot: every call re-solved, result-only cut, both phases, unfinished
  snapshots admitted. It holds 6,707 prefixes; all 222 episodes are clean.
- Removed: 0048 / 0070 dropped; 57 duplicate initial states skipped.
- Every improve entry carries the class `pkval.end_class` gives on the restored state. Entries with no class were left
  out: T4 501, T3 824, T1pub 984 (infeasible inside the parent's structure, or diverged).

| cell#class | base | initial | flash | total | problems |
|---|---|---|---|---|---|
| T4\|improve#sheets | 1,791 | 47 | | 1,838 | 88 (cell) |
| T4\|improve#bare | 2,182 | | | 2,182 | |
| T4\|improve#post | 1,296 | | | 1,296 | |
| T4\|repair | 388 | 41 | | 429 | 41 |
| T3\|improve#feas | 752 | 12 | | 764 | 50 (cell) |
| T3\|improve#post | 320 | | | 320 | |
| T3\|repair | 186 | 146 | | 332 | 146 |
| T1pub\|improve#feas | 466 | | 1,329 | 1,795 | 8 (cell) |
| T1pub\|improve#post | 173 | | 401 | 574 | |
| T1pub\|repair | 1,219 | 9 | | 1,228 | 9 |

- share_post (post / improve states of base episodes): T4 .225 (1,296 / 5,770), T3 .169 (320 / 1,896), T1pub .204
  (173 / 848).
- T1pub improve covers 8 circuits. Yan_AZ now has 27 feasible starts (drc), and Qu2017_AZC still has none.

### QUOTAS.json (64 starts, variant A + T3 shift)

| key | starts | fixed / learner |
|---|---|---|
| T4\|improve#sheets / #bare / #post | 8 / 8 / 4 | 4/4, 4/4, 2/2 |
| T1pub\|improve#feas / #post | 10 / 2 | 5/5, 1/1 |
| T3\|improve#feas / #post | 10 / 2 | 5/5, 1/1 |
| T1pub\|repair / T3\|repair / T4\|repair | 8 / 7 / 5 | 4/4, 4/3, 3/2 |

### K_c (installed as the spec states, `configs/b1_9b_pkb1.yaml` dopt.pkpo_K)

| cell | K_c | spec source (STAGE6_GEMINI.md:99-104) | the cited line |
|---|---|---|---|
| T4\|improve | 3 | p .279, "weighted mean ... PAGE_t4d1:321" | PAGE_t4d1:321 gives bare .135 / sheets .380 / post .375 and no weights; the equal-weight mean .297 gives K 2 |
| T1pub\|improve | 3 | 55/240 = .229, MOVES_T1pub.md:11-19 | as cited; with first feasibility counted the rate is 47/240 = .196, which gives K 4 |
| T3\|improve | 4 | 20/96 = .208, DISCRETE_READOUTS:40 | as cited |
| T1pub\|repair | 4 | .12, PATH.md:258; round(7.33) = 7 capped at N/2 = 4 | as cited |
| T4\|repair | 1 | .50, PAGE_t4d1:321 | as cited |
| T3\|repair | 1 | .50, "PAGE_t4d1:321; 30/30 held-out" | no T3 line at the cited place |
| T2pub\|improve | 1 | .46, JUDGEMENT.md:354 | as cited (cell not drawn) |

### Parts of the spec not built as written

- **T2pub L_10 XFOIL basin operator.** No code path exists (no T2pub finisher in the harness, the kits or lsearch). The
  T2pub shift is recorded in VARIANT.yaml `shifts_not_applied` and is never drawn; today's rule did not fire it.
- **T3|improve source.** `lab27/r5work/pool` holds no T3, so the spec's "stored T3 episodes behind lab27/r5work/pool"
  do not exist. T3 improve starts come from the drc collection only. `pool_r3h_9b` has 1,834 T3 improve entries, but
  the spec does not name it, so it is left out.
- **K_c sources:** see the table above.

### Expected minutes per update

The spec estimates variant A at ~32-40 min per update. This is not measured yet; 98j writes update 1's phase times to
`pkb1/phase_times_u1.txt` and its log.

### Stop

- The progress rule, mode `gpg_mix1_pkb1`, window 6 (first decision at update 18).
- The think line: when `progress.jsonl` `think_budget` is above .15 on two updates in a row, 98j touches `STOP_REQUEST`.
- Or touch `pkb1/STOP_REQUEST`.

98k then measures T4 10x3, T1pub 4x3, T3 10x3 and T2pub 10x3 with harness_rs1, against imp1g17's stored 98i episodes
and against cs3. The variant-A reading is T4 (b) of the best-class finished S_40 (`score_pkb1g<N>_vs_imp1g17`).

## 21. Stages 98l / 98m: path stage 7 = txr1, T1pub search trees (coordinator 12-17 23:00)

Spec: `analysis/training_path_20261215/STAGE7_GEMINI.md` 2.1-2.6 and 4, with the amendments of PATH.md block "Stage 7
(txr1), settled 12-17 23:00": no experience replay; the one-pass operator; the repair join in score.py's q form;
archive starts from distinct cells. Installed files are copied in `up_p8/orchard` (`impl_txr1`, `stages`, `txr1_prep`).

### State at 23:10 12-17

- Chain 188423 ended at its 60-idle-minute limit at 22:59. Its successor **189365** (orchard-community-4, four H100s)
  started 23:00, and the next successor 189796 is queued.
- Start weights: `dopt_b1_9b/merged_pkb1g18` = pkb1 step 18 (98k's `adapter_step18`, sha1 7ccab7603063) merged on
  merged_imp1g17 (`txr1_prep/merge_pkb1g18.sh`, OK 23:06:48, 248 modules; `merged_pkb1g18.SHA1SUMS` 17 lines).
- **98l_txr1_9b started 23:09:04** in job 189365: fresh LoRA r64/a128, KL .05 low_var_kl to merged_pkb1g18, lr 1e-5,
  token-mean, checkpoint every update with Drive backup (b1_stage_9b.sh's loop), resumable across chain jobs.

### What the code does (impl_txr1 = impl_pkb1 + the txr1 paragraphs)

- **Trees** (`agent_loop.py _tree`). A T1pub improve or repair start has 8 sessions. The 4 even sessions each run one
  trunk of 3 counted calls; a repair trunk does not stop at its first feasible design. Each trunk's state is written
  with op end to `<uid>__s<sess>t.jsonl`. Two leaves then reopen from that log at once, each on its own harness worker,
  for 3 counted calls each. The odd sessions return no rows. Every turn is trained: trunk turns are weighted 1/3 and
  leaf turns 1/6.
- **Operator** (`t1tree.py one_pass`, amendment 2). One pass over the circuit's continuous parameters in the order of
  `PubAnalogEnv.legal_edits(d)` without SET_M. For each parameter it tries x0.8, then x1.25 (inside the box), takes the
  first improvement (`rank_key`), and moves on. Each parameter gets at most 2 solves, and no design is solved twice.
  The same rule applies to d0 and every leaf. Runs go in their own processes in lsearch's node slots, with their own
  cache `txr1/op1p_cache` (key = problem version | design key | operator version).
- **Returns** (`t1tree.leaf_return`).
  - Improve: G+ = wbar max(0, B_end - B_0) and D = -wbar max(0, B_0 - B_end), with B = F(O(d))/s (s from the frozen
    s table, fallback FOM(d0)) and wbar the S_40-weighted path to the end incumbent. A leaf with no strict raw gain gets
    0 and no operator run.
  - Repair: violation-reduction credit before the first feasible call, then w(c_feas)(0.5 V + 0.5) plus
    wbar_feas (q - 0.5).
- **Advantages** (`adv.py dopt_txr1_advantages`, `trainer.py _txr1_advantages`, adv_version txr1).
  - Leaves: max@K_eff LOO on G+ plus RLOO on D over the tree's valued leaves, plus (R_bl - R_b,other)/2 within the trunk.
  - Trunks: max of their leaves' G+ and the mean of their D, with K_trunk = clip(round(K_c/2), 1, n_trunk/2).
  - Each level is scaled by estimator g's per-cell scale. The return term goes only to physically valid rows (parsed
    and under 8,000 think tokens).
  - Every row adds the soft overlong term (0 at 6,400 to -0.1 at 8,000; -0.1 when invalid or at the budget), minus its
    level's mean.
  - T4 and T3 cells use pkb1's estimator with this length term.
  - Progress: v_hat of fresh leaves and first rows of fixed-pool starts, mode `gpg_mix1_txr1`, window 6. The think
    line is .15.
- **Archive** (`pool.py`, amendment 4). A leaf end state enters keyed (circuit, M tuple): a feas cell keeps the higher
  operator value, a post cell is admitted when new. A T1pub learner slot draws an archive cell not yet used in the
  update; once those run out, it uses the plain learner store. Archive entries are exempt from the age and capacity
  limits.
- Draw (`QUOTAS.json`): T1pub|improve #feas 16 / #post 4, T1pub|repair 12, T4|improve #sheets 4 / #bare 4 / #post 4,
  T3|improve #feas 6 / #post 2, T3|repair 7, T4|repair 5. Fixed and learner slots are split half and half, the odd slot
  going to fixed. pool_pkb1 is reused with no new offline data.

### Amendment 3: the form used

`dopt/score.py q_of`: q = Q_FEAS + (1 - Q_FEAS) clip(f, 0, 1) with Q_FEAS = 0.5 and f = (x - o)/(b - o) for a maximised
objective. That is ".5 + .5 x normalised value", with the value normalised between the problem's *ordinary* and
*better* witnesses (log positions when q_scale is log). The witnesses are private, so `t1tree.q_join` calls `q_of` on a
pseudo-problem whose two levels are the stage's frozen record table `impl_txr1/configs/q_table_txr1.json`
(`scripts/q_table_txr1.py` over pool_pkb1's 559 stored T1pub episodes):

- ordinary = median first-feasible FOM;
- better = best feasible FOM;
- a circuit without a feasible record (Qu2017_AZC) pays Q_FEAS.

F/s alone was not used: the finished U = F/s exceeds 1 for 57-100% of L_20-finished designs per circuit, so
clip(U, 0, 1) would saturate.

| circuit | episodes | feasible | ordinary | better |
|---|---|---|---|---|
| Alfio_RAFFC | 47 | 44 | 3308.6 | 5806.5 |
| HoiLee_AFFC | 60 | 58 | 1836.5 | 6703.7 |
| Leung_DFCFC1 | 43 | 41 | 756.7 | 1173.8 |
| Leung_DFCFC2 | 136 | 135 | 1301.9 | 3347.6 |
| Leung_NMCF | 99 | 98 | 345.4 | 1373.3 |
| Leung_NMCNR | 30 | 27 | 2828.7 | 3361.4 |
| Qu2017_AZC | 7 | 0 | - | - |
| Ramos_PFC | 130 | 129 | 204.1 | 1226.8 |
| Yan_AZ | 7 | 2 | 58065.3 | 128205.9 |

### Built otherwise than written

- ExGRPO buffer, injected trajectory, LUFFY loss and tau*: left out (amendment 1).
- L_40: replaced by the one-pass operator (amendment 2).
- Tree placement: the tree runs in the 4 even sessions of a start, and the odd sessions return no rows. The rollout's
  8 sessions per start are fixed, and 4 trunks x 2 leaves is the spec's geometry.
- A trunk with no call left forks no leaf. It is valued on its own path and enters the trunk level, which is spec 2.3
  A's "trunk turns only".
- Validity (vids): only trajectories whose valued segment parsed and stayed under 8,000 tokens get the return term. An
  invalid row inside a valued tree keeps only its length term.
- ppo_mini_batch_size stays pkb1's 64 prompts. veRL requires it to be no larger than train_batch_size; the optimizer
  steps per update follow the row count as in pkb1.
- `txr1/START.env` line 5 (START_REASON) is unquoted. Sourcing it prints "12-17: command not found" and sets nothing
  else wrong. The file is frozen by START_USED.sha1 and is left as it is.

### Stage order and files

`98k_evalpkb1_9b` (done) -> **`98l_txr1_9b`** (running) -> **`98m_evaltxr1_9b`** -> `99_evalrs1k_9b` (done).

98m is 98k's form, built by `txr1_prep/make_eval_txr1.py` (eval_txr1.sh, readouts_txr1.sh,
`txr1_prep/REFS_txr1.env`). Its references are pkb1g18 (98k's episodes; primary reading T1pub raw (b) with se over
circuits and seeds, (a) per circuit), imp1g17 (98i's episodes, a third pairing in readouts_txr1.sh) and cs3. It reports
T4 (v4.2 scorer and pair3), T3 and T2pub beside the primary reading.

| file | md5 |
|---|---|
| stages/98l_txr1_9b.sh | 53fd0437fc11f1392a3fa5fc3f2dd829 |
| stages/98m_evaltxr1_9b.sh | 914de2c418d866087aa9e9392ea003c6 |
| impl_txr1/MD5SUMS (31 files, checked by 98l) | 0a004f6ff5060d4b97f87a1bcf41d894 |
| txr1_prep/eval_txr1.sh | e5e6b7e8387669b46703c5564dc51414 |
| txr1_prep/readouts_txr1.sh | 63c10153f2c4503aebb60bc54fcbeb59 |

### 21.1 Update 1: phase times, and the resume with impl_txr1b (12-18 00:50)

`txr1/phase_times_u1.txt`; pkb1's update 1 is beside each line.

| phase | txr1 u1 | pkb1 u1 |
|---|---|---|
| gen | 2,876 s (503 tok/s/GPU) | 1,547 s (728 tok/s/GPU) |
| update_actor | 1,684 s, 22.4 M tokens at 13,328 tok/s | 432 s, 6.0 M tokens at 13,905 tok/s |
| step | 5,452 s | 2,258 s |
| rows / trained | 1,775 / 1,317 | 1,371 / 384 |

- **Generation.** The time beyond pkb1's was spent waiting on the operator. A T1pub solve is ~21 s, so a pass is 24-40
  solves = 8-14 min (e.g. Leung_NMCNR: 16 parameters, 24 solves, 534 s). In txr1 a leaf requested O(d0) and O(d_end) only
  after its last call. At 23:38 all 128 trunks had ended, but only 119 of 256 leaves; 41 operator runs were running.
- **Fix (impl_txr1b):** returns are unchanged; only harness_worker.py and t1tree.py differ.
  - A tree segment starts the operator run of d0 at the trunk's open.
  - After every step it starts the run of the held raw-feasible incumbent: better than d0 for improve, any for repair.
  - O(d0) is read only for a leaf that gained; a leaf without a strict raw gain returns 0, as before.
  - Stopped at an update boundary as at page 18.6: `txr1_prep/watch/stop_watch.sh` touched `txr1/STOP_REQUEST` at
    00:46:23 after checkpoint 1. 98l ended rc 0 at 00:49:40.
  - **`98l_txr1b_9b`** (stage md5 7b001e0be04966ff394b20997024dfbe; impl_txr1b/MD5SUMS 8ac5245b77643cf36ef9e1732b2ef8ce)
    moved DONE and STOP_REQUEST aside and resumed from step 1 at 00:49:56. 98m sorts after it.
- **Actor.** The time follows from training every tree turn (1,317 trained rows against pkb1's 384) at pkb1's per-token
  rate. The spec asks for this, so it is not changed.
- **Update 1's tree record:**
  - 32 tree starts, 252 leaves valued, 0 unvalued.
  - G+ > 0 on 53% of T1pub improve leaves (mean G+ .069, mean D -.020) and on 64% of repair leaves (mean .336).
  - 55 archive cells.
  - Progress .195 (T4 .414, T3 .104, T1pub .088); think-budget rate .042.
- Update 2's phase times: `python3 impl_txr1b/scripts/phase_times.py txr1 2`. The stage writes only update 1's file.

### 21.2 impl_txr1c: fixes from the stage-7 code review (coordinator 12-18 00:00)

Review: `analysis/training_path_20261215/STAGE7_CODE_REVIEW_gemini.md`, "Errors" 1-10. impl_txr1c = impl_txr1b with
adv.py, pool.py, t1tree.py, agent_loop.py, trainer.py and configs/b1_9b_txr1.yaml changed (`MD5SUMS` md5
e853afd30e38837c71957fe458f6cde9); stage `98l_txr1c_9b` md5 4032960ac146e1d95d2ffb6cce841753.

1. **One optimizer step an update.** `actor.ppo_mini_batch_size` is now 224 prompts = 1,792 rows. That is the most an
   update can train: T1pub 32 starts x 4 trees x (4 + 2 x 4) rows, plus T4 / T3 32 starts x 8 first rows.
   - veRL's `train_batch_size >= ppo_mini_batch_size` check (`workers/config/actor.py validate`) applies only without
     `use_dynamic_bsz`, which is why rs1k's 384 > 128 ran.
   - The batch is padded to a multiple of `ppo_mini_batch_size x n` (`trainer_base.py _get_required_batch_multiple`,
     `upsample_batch_to_divisible_size`).
   - The actor then takes padded rows / (`ppo_mini_batch_size x n`) steps (`engine_workers.py`, mini_batch_size per dp
     rank). Updates 1-2 at 64 took 3 steps of 512 rows.
2. **Archive key with the class.** Keys are now `feas|<pid>|<M>` and `post|<pid>|<M>`. Entries stored under the txr1
   key get their own `cls` prefix when the state is loaded (`pool._arch_rebuild`); `arch_used` is mapped the same way.
3. **Tree members.**
   - A leaf, or a solo trunk, is a member only when it is valued and every row of the segment is physically valid.
   - A trunk is a member when every trunk row is valid and it has at least 1 member leaf. Its backup is the max of G+
     and the mean of D over its member leaves.
   - The same-trunk pair term applies only when both leaves are members; v_hat is set on members only.
   - A level with fewer than 2 members gets no return term; rows of non-members keep the length term only.
4. **Archive near the cap.** A tree cell's end state is admitted only with remaining >= L1 + L2 (= 6). An archive
   entry is drawn only with remaining >= L1 + L2.
5. **Length baseline per depth.** b^u = the mean over the rows at the same position within their segment, per level
   (trunk + solo / leaf). The single scale per cell stays.
6. **Segment value from the row stamped `first`**; v_hat is attached to it. In update 1, `g/rows` T1pub improve 240 +
   repair 136 = 376 = leaf members + trunk members, against `txr1/leaves_valued` 252 and at most 128 trunks. Row order
   therefore held: had `rr[0]` not been the first row, a leaf would have carried no `pv` and counted nothing.
7. **Flat T4 / T3** use impl_pkb1's rule: a group with any unvalued sibling gets no return term. Members are the valid
   siblings, and fewer than 2 members means no return term.
8. **Turn weights.** A trunk's rows share 1 and a leaf's rows share 1/2 (divided by the segment's row count), so a full
   tree weighs 8 units.
9. **Small fixes.**
   - The think line keeps one progress line per step.
   - `t1tree.one` creates the directory before writing `.fail`.
   - The solo-trunk path sends `close` on an exception.
   - The progress mode tag is now `gpg_mix1_txr1c`, so the progress windows count from the first update under
     impl_txr1c.

q_scale: `dopt/score.py q_of` reads `problem["objective"].get("q_scale", "linear")`. T1pub objectives are
`{name, units, direction: max}` with no q_scale, and `t1tree.q_join` passes a copy of the problem's own objective, so
the join is on the linear scale, as in the tables.

Versions by update: update 1 impl_txr1; update 2 impl_txr1b; from update 3 impl_txr1c.

10. **Operator runs started at segment open only** (harness_worker.py, not a review item). impl_txr1b started a run
    after every step for the held incumbent. In update 2 that gave 209 operator requests by 01:22 (update 1: 135 in all),
    only 38 finished 32 min into generation, and solves averaged 31 s against 22 s in update 1 on the job's 64 CPUs.
    impl_txr1c starts a run only when a segment opens: d0 at the trunk's open, and the trunk's end incumbent when its
    leaves open (shared by both); then, as in txr1, at the leaf's end for what is still missing.

Resume, 12-18:
- Update 2 (impl_txr1b) wrote checkpoint 2 at 02:40. The watcher `txr1_prep/watch/stop_watch_c.sh` touched STOP_REQUEST at 02:40:10.
- 98l_txr1b_9b ended rc 0 at 02:50:22.
- 98l_txr1c_9b resumed the run from step 2 at 02:50:32 with impl_txr1c.
- Update 2's progress (mode gpg_mix1_txr1): .222 (T4 .274, T3 .186, T1pub .211), think_budget .061.
- `rollouts_gpg/step00003` holds 334 logs from txr1b's step-3 generation, cut off by the stop. Those rows were never trained.

Update 3, the first on impl_txr1c (checkpoint 3 at about 04:25):
- Optimizer steps: one per update. Update 3 logged `actor/ppo_kl_mb*` for one mini-batch; updates 1 and 2 logged three.
- Archive: 156 cells (95 after update 2, which used the old keys).
- txr1/leaves_valued 252.

| phase | txr1c u3 | txr1 u1 | pkb1 u1 |
|---|---|---|---|
| gen | 2,843 s (491 tok/s/GPU) | 2,876 s | 1,547 s |
| update_actor | 1,526 s (21.6 M tok, 14,185 tok/s) | 1,684 s | 432 s |
| step | 5,159 s | 5,452 s | 2,258 s |
| rows / trained | 1,756 / 1,267 | 1,775 / 1,317 | 1,371 / 384 |

Update 3's progress (mode gpg_mix1_txr1c, the first window): .253 (T4 .598, T3 .124, T1pub .124), think_budget .039.

### 21.3 impl_txr1d: operator runs solve ahead in parallel (coordinator 12-18 04:30, generation phase)

**Where update 3's generation went** (`txr1_prep/gen_split.py` on `rollouts_gpg/step00003`; a session's own decisions
run back to back from its open, each taking its reply latency plus harness time):
- Generation ran from 03:00:26 to 03:47:37, 2,830 s.
- Mean requests in flight per 5 min: 218, 125, 96, 48, 24, 6, 1, then 0.
- The last leaf reply ended at 03:34:32, so the final 785 s had no request in flight: GPUs idle, waiting for operator
  runs.
- Leaves opened between 03:04 and 03:21 as their trunks ended.
- After its own last reply, a leaf waited for its operator runs a median 630 s (p90 1,387 s). Flat sessions waited a
  median 384 s for their searches.
- The wait is the run on the leaf's end incumbent. It can only start when the leaf ends, and it is ~25 sequential
  solves (~500 s).

**Change (impl_txr1d, t1tree.py only).** An operator run in its own process now solves ahead, in parallel, every
candidate the sequential pass can meet in its next D solves, either way each comparison goes:
- Accepted: the next parameter on the new design. Not accepted: the next entry. That is 2^D − 1 designs.
- It then walks the sequential pass's own path: those solves are counted and the rest discarded.
- Width W = 1 + the free node slots it can take among the top 40 of the 48 (non-blocking), at most 15; D is the largest
  depth with 2^D − 1 ≤ W.
- With no free slot it is the sequential pass itself, so the bulk phase is unchanged and the tail uses the idle CPUs.

Unchanged: the operator, its path, values and calls, OPERATOR_VERSION and the cache. Returns, draws, estimator and the
progress mode gpg_mix1_txr1c are unchanged too.

The pool is forked before the run takes extra slots, since forked workers inherit open slot files.

On one stored update-3 run (17 parameters, 24 calls, 15 acceptances), impl_txr1d at width 7 gave:
- the same best value, path and calls;
- wall 238 s against 506 s, with 56 solves run.

**Not chosen.**
- (a) Overlapping the reference pass with the wait: rows reach the trainer only when every session has ended, so this
  needs the veRL step reordered.
- (c) Ordering the runs: in the tail, runs start as soon as they are spawned.

Stage `98l_txr1d_9b` md5 222c6781f45247eadb27eef981dd486e. Switch: the watcher `txr1_prep/watch/stop_watch_d.sh`
touches STOP_REQUEST after checkpoint 4.

**Update 5, the only update on impl_txr1d.** Its generation span was 2,949 s, with 767 s after the last reply (05:57 to
06:46). Leaves waited a median 608 s after their last reply.
- 125 of 144 operator runs found no free slot and ran at width 1.
- Runs ending after the last reply: 68, holding 21,259 slot-seconds of work in that time; 23 of them started after it.
- The tail is a burst of runs started at leaf ends, so it is CPU throughput, not sequential chains. Solving ahead in
  parallel only helps when slots are free.
- 59 of the 126 leaves whose final incumbent differs from their trunk's reach it before their last decision; the other
  67 reach it at the last decision.

**impl_txr1d had no `configs/q_table_txr1.json`** (DOPT_T1P_QTABLE). The local copy lacked it; impl_txr1c had received
it by a copy on Orchard. In update 5, a repair leaf whose return needed the join had `t1tree.q_table()` raise, which
leaves it unvalued. The file was added to impl_txr1d at 06:58 as a new file, and impl_txr1e carries it.

### 21.4 impl_txr1e: reference pass during the operator wait (coordinator 12-18 04:30, candidate a)

- **Agent loop** (ray env `DOPT_TXR1_DEFER=1`): leaves, solo trunks and flat sessions hand back their rows at their last
  reply. Their operator / search waits, harness `end` and value computation run unchanged in a background task on the
  agent-loop worker's loop. The task writes exactly the stamped values to `rollouts_gpg/stepN/defer/<uid>__s<sess>*.json`.
- **Trainer, `_balance_batch`:** first the reference pass on every row (balanced and padded as usual, pads cleared).
  Then it waits for the value files and writes the values into the rows (`_patch_deferred`). Then the advantages, the
  zero-advantage drop and the pool observation run as before.
- **Trainer, `_compute_ref_log_prob`:** reuses that pass for the kept rows. The new pad rows (no loss) get
  rollout_log_probs. On any error it falls back to the stock pass.
- **Unchanged:** returns, advantages, drops, draws and the operator.
- **Costs and side effects:**
  - The reference pass runs on all ~1,780 rows instead of the ~1,270 kept.
  - The deferred sessions' `reward_score` (a metrics field only) is 0.
  - A finish that fails leaves its rows unvalued rather than dropping the session.

Stage `98l_txr1e_9b` md5 43505851774f89ee5998604f980b2203. Switch: `stop_watch_e.sh` after checkpoint 5.

**Update 6, the first on impl_txr1e** (resumed 07:31:23 from step 5; checkpoint 6 written ~09:00).

| phase | update 5 (impl_txr1d) | update 6 (impl_txr1e) |
|---|---|---|
| gen (until the last reply) | 2,958 s | 1,582 s |
| ref | in step, ~700 s | 1,409 s on all 1,812 rows, overlapping the operator wait |
| defer wait after ref | n/a | 1.5 s |
| update_actor | 1,553 s | 1,699 s |
| step | 5,294 s | 4,801 s |

- All 512 value files were written, with 0 errors. 256 of 256 leaves were valued, against 21 segments unvalued in update 5
  (the missing q table).
- The rows kept for the actor were 1,301; 491 pad rows took rollout_log_probs.
- The operator tail now ends inside the reference pass, so the GPUs no longer sit idle waiting for it. The step's
  remaining excess over cap1 is the reference pass on every row (1,409 s) and the actor update.

### 21.5 The operator tail after generation, updates 13-15 (coordinator 12-18 20:40)

**Bound: the job's CPUs.** The job's 64 CPUs are 32 physical cores (Xeon 8481C, 2 threads per core; cpuset
0-3,8-19,88-107,112-123,192-207).
- **Slot cap is full.** All 48 operator slots (`DOPT_LS_SLOTS`, `lsearch._take_slot`) stay taken from a few minutes
  into generation until the queue empties: ~44 runs plus speculation extras.
  - Update 14: queue 43-63 from 17:55 to 18:25, empty at 18:30.
  - Update 15: queue 35-43 from 19:30 to 19:40, empty at 19:55.
- **Solves slow with concurrency.** Seconds per solve, as a ratio of the problem's median over all 2,072 runs:
  - x0.50-0.57 with under 10 runs at once;
  - x0.84-1.09 with 10-19 runs;
  - x0.98-1.37 with 20-49 runs.

  48 single-threaded runs on 32 cores run each solve at about half speed. More slots would not add throughput.
- **Work left when generation ends:**

  | update | solves left | queued | running | last run ends |
  |---|---|---|---|---|
  | 13 | 1,551 | 42 | 47 | +1,026 s, 281 s after the reference pass |
  | 14 | 2,264 | 51 | 43 | +1,785 s, 1,117 s after the reference pass |

  No operator run is started after generation ends: every leaf's runs are requested at its end.
- **Serial part:** only the final drain after the queue empties (update 14: 18:30-18:39), with run walls of 450-700 s.
  Ordering or wider speculation could shorten only that part. The queue phase is CPU-bound, so no impl_txr1f was built.

**CPUs for the next chain submission: 96 (48 physical cores, one per slot).**
- At ~12 s per uncontended solve, update 14's 2,264 solves on 48 cores take ~570 s, inside the 668-745 s reference
  pass.
- Where it is set: `#SBATCH -c 64` in `dopt_sft/chain_v3.sh` (line 6). The chain resubmits that file itself (line 33).
- What follows the count automatically: `DOPT_B1_CPUS` follows `SLURM_CPUS_ON_NODE` (`scripts/b1_stage_9b.sh` 127), so
  `DOPT_AGENT_THREADS` becomes 5 (80 harness processes). `DOPT_LS_SLOTS` stays 48.
- **No node can take 96 CPUs and 4 GPUs at once today (12-18 20:35):**
  - orchard-community-4 has 204 of 208 CPUs allocated; 68 would be free after job 189365 ends.
  - community-0 to community-3 have all 8 GPUs allocated.
- Pending job 189796 (-c 64) is untouched.

## 22. exr1 build (path stage 8, coordinator 12-19 05:45; STAGE8_GEMINI.md sections 2, 3, 5)

- impl: `dopt_b1_9b/impl_exr1` (impl_txr1e + the delta in `up_p8/orchard/impl_exr1`), MD5SUMS md5 0d35289708c0, 38 files, no CR.
  Imports clean under both pythons; `dopt_gpg_luffy` registered; KL wrapper gives 0 and zero gradient on marked tokens;
  yaml: families T1pub T2pub T3 T4, mini-batch 288, trees for T1pub, T3, T2pub.
- data: `pool_exr1` (14,206 prefixes; T2pub 3,448 from lab27 r5work, 50 training airfoils, none held out; share_post T2pub
  0.051, T3 0.299, T1pub 0.271, T4 0.246); `merged_txr1g19` (txr1 step 19 adapter sha1 37afc414cd8b on merged_pkb1g18).
- fin_t2cd on the 50 design-0 roots (16 workers): wall median 53 s, p90 94 s, max 146 s; 48/50 reach the 40-call cap;
  CD down 34% median. Cached in `exr1/t2cd_cache`.
- s_P T2pub: 45 from stored design-0 episodes, 5 from the pool entries' own scale (design 0 has no stored initial episode;
  T2pub_22's design 0 does not converge on XFOIL here).
- File vs code: T2pub is registered in harness_rs1 (the txr1 FAMILIES list was configuration); the edit menu is MOVE_CP
  +-0.004 on u1-u3/l1-l3, SET_LE_RADIUS for u0, not "7 CST +- step"; pkval had no T2pub end class; mini-batch 2048 < the
  ~2,290 rows of an update; no per-token entropy in bypass mode (ties by lowest mean surprisal); T3 finish cache is by
  class; 98m deletes its merged weights (rebuilt here).
- Gate `stages/98n_exr1_9b.sh` waits for `exr1_prep/GO`; `watch_98m.sh` runs the section-3 rule when 98m ends. 98o staged,
  not installed.

## 22.1 exr1 start, update 1, switch to impl_exr1b (12-19)

- Confirmed draw (coordinator 06:45): T3|improve 24, T3|repair 7, T2pub|improve 20, T4 8 + 5, T1pub 0; start merged_pkb1g18;
  primary held-out target T3 (b). 98n_exr1_9b started 06:39:45.
- Update 1: step 5,223 s = gen 1,171 + reference pass 1,544 (first forward 803) + actor 2,376 + sync/save 34; 1,470 rows
  (1,136 trained, padded to 2,304 with 128-token zero-mask rows). K_T2pub = 1 (p 0.607 of 145 fixed-pool leaves).
  G+ > 0: T2pub 61%, T3 improve 38%, T3 repair 100%.
- Capped fin_t2cd: 130 of 160 runs stopped at 40 calls; 21 one-weight leaves had G+ > 0 (median +1.6% of F0).
- impl_exr1b: fin_t2cd to a full sweep without acceptance, bound 700 calls (finn's max on cs3's 30 final designs), own
  cache t2cd_cache_b, mode gpg_mix1_exr1b, k_table_exr1b.json, T2pub replay + archive moved to exr1/exr1b_aside.json,
  mini-batch 287 (row bound 2,290). Pre-warm of 1,658 fixed T2pub incumbents: 72 s / 149 s / 342 s (median / p90 / max),
  65 / 117 / 237 calls, none at the bound.
- Switched: STOP_REQUEST 08:20:09 after checkpoint 1; 98n_exr1b_9b resumed from step 1 at 08:30:23; aside 17 replay
  records + 29 archive entries (19 airfoils). adv_scale is an EMA (beta 0.2): the capped T2pub seed is below 10% after
  11 updates.
- Update 2 (first exr1b, 12-19 10:14): K_T2pub 2 (p .323 of 62 fixed-pool leaves); G+>0 75 of 125 valued T2pub leaves (one
  weight 8, more 67); 182 fin_t2cd runs, all full sweep, 0 at bound; 407 of 408 leaves valued; defer wait 1.9 s after a
  1,237 s reference pass; step 4,643 s = gen 1,078 + ref 1,237 + actor 2,210 + 34; 1,482 rows trained (2,296 padded).

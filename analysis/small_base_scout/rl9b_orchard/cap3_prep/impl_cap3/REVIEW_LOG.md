# B1 implementation: review log (2026-12-03)

Scope: method and data only.

Two reviews of `impl/` were checked point by point against veRL 4f8f090a (local pin, plus `verl/checkpoint_engine/base.py` fetched at the commit) and the harness at 050c97f (`.claude/worktrees/confident-hodgkin-3ec799`). Every point was confirmed against source and fixed; none was rejected. Nothing has run. `py_compile` is clean on `dopt_rl/*.py`, `bash -n` is clean on `scripts/*.sh`, and both yaml files parse.

## veRL review

### V-D1. Ray workers get literal `${oc.env:...}` strings: **fixed**
- **Source check.**
  - `main_ppo.py:64-78` merges `ray_init.runtime_env` with `OmegaConf.merge`, which keeps interpolations, and calls `ray.init(**OmegaConf.to_container(ray_init_kwargs))`, which defaults to `resolve=False`.
  - `{**ray_init_kwargs}` (line 76) resolves only the top-level leaves (`num_cpus`, `_temp_dir`). The nested `env_vars` stay unresolved.
  - Neither `auto_set_device` nor `validate_config` (`utils/config.py:122-252`) resolves the config.
  - Ray's own `${VAR}` substitution in env_vars cannot recover the value either, because no variable is named `oc.env:X`. The workers get the literal string or an empty one.
- **Change.** `trainer.py` `main()` calls `OmegaConf.resolve(config)` right before `run_ppo`.
  - Every referenced variable is exported in the driver: `b1_stage.sh` exports the `DOPT_B1_*` variables, and the bundle's `env.sh` exports `DOPT_SOLVERS`, `DOPT_PY`/`DOPT_PYTHON`, `DOPT_NGSPICE`, `DOPT_XFOIL`, `DOPT_PDK`, `DOPT_SLIC_BIN`, `SLIC_REPO`, `DOPT_LOADBENCH_TB` and `DOPT_ANALOGGYM` (`slurm/dopt_bundle_build.sh:105-116`, the env.sh it writes).
  - veRL's own yaml has no `oc.env` or `hydra:` interpolations, and the TaskRunner resolves the config at its start anyway (`main_ppo.py` `TaskRunnerV1.run`). Resolving earlier in the driver therefore gives the same values.
  - The `env_vars` block in `b1.yaml` stays. Its values now equal the driver environment the workers inherit; a comment explains why the resolve is needed.

### V-D2 = H-D1. Update 1's deferred checkpoint is saved with vLLM awake: **fixed**
- **Source check.**
  - Stock `fit` saves before `on_step_end` (`trainer_base.py:481-488`), while the replicas sleep from `on_sample_end` (`trainer_sync.py:40-42`).
  - `on_step_end` → `update_weights` ends with `rollout.resume(tags=["kv_cache"])` (`engine_workers.py:877`).
  - `FSDPEngine.save_checkpoint` calls `load_fsdp_model_to_gpu` under param offload (`transformer_impl.py:886-890`). The base is fp32, about 27 GB per GPU at 4-way sharding, which comes on top of 0.9 × 80 GB of vLLM memory.
- **Change.** In the gpg branch of `_decide_trigger`, after `trigger.json`, the code now runs:
  1. `checkpoint_manager.sleep_replicas()` (`checkpoint_engine/base.py:467`, `@auto_await`, the call `on_sample_end` uses);
  2. `PPOTrainerSync._save_checkpoint(self)` under the `save_checkpoint` timer;
  3. `checkpoint_manager.update_weights(global_steps)` under `update_weights_resync`.
  - The rate is computed before step 1, so the extra sync is outside the timed window. It happens once, at update 1, and only when GPG continues.
- The harness review's version of this fix was used (the same calls, with the resync timed under its own name).

### V-D3. Branch rows indexed without `maybe_fix_3d_position_ids`: **fixed**
- **Source check.**
  - `tensordict_utils.py:910-915`: nested 3-D `position_ids` lose `_ragged_idx` through pickling. veRL calls the fix on fetched data before indexing (`engine_workers.py:284, 322`).
  - The V1 agent loop builds (4, L) position ids for every row when the processor has `get_rope_index`, text-only rows included (`agent_loop.py:951-996`, `agent_loop_tq.py:194-206`). The stored field is then 3-D nested.
  - `_retain_branch_rows` fetches many rows through TransferQueue and indexes them with `td[n]`.
- **Change.** `maybe_fix_3d_position_ids(td)` right after the `kv_batch_get` in `_retain_branch_rows`. It does nothing for 1-D position ids.

## Harness review

### H-D1. Same as V-D2: **fixed** (above)

### H-D2. The harness ran in the veRL env, not on measurement's stack: **fixed**
- **Source check.**
  - Measurement renders client-side and solves under the bundle python: `dopt_v4_measure_cs1_stage.sh:33` sets `HPY=$DOPT_PY`, and `:139` runs `dopt.cli llm`. `dopt/llm.py` calls `render_ids` and sends ids to `/v1/completions`. Its docstring states "measurement, RL and SFT rows see the same ids".
  - The bundle python pins transformers 5.25.1, tokenizers 0.23.3 and jinja2 3.1.6 (`dopt_bundle_build.sh:51-53`). It also pins numpy / scipy / libopenblas / scikit-fem build for build to the dopt env (`:50`, `:55-67`). envs/verl has transformers 5.12.1.
  - The old `agent_loop.py` restored, rendered (`render_ids` with the veRL tokenizer), stepped and solved in the veRL process. So T3 / T4 in-process solves and every printed reading came from the veRL env's numerics.
- **Change.**
  - New `dopt_rl/harness_worker.py`: a JSON-lines server started as `$DOPT_PYTHON -m dopt_rl.harness_worker --tokenizer <snapshot>` with `PYTHONPATH=<harness>:<impl>`. It imports only `dopt` and `dopt_rl.reward`, and loads the tokenizer with measurement's own `dopt.llm.load_tokenizer`.
  - Its ops: `hello` (close ids from the measurement tokenizer), `open` (restore + first fit / render), `step` (held state before, `step_reply`, held state after, `call_reward`, next fit), `end` (end-state fit, `ep.write`) and `close`.
  - The session-continuation rules moved with it unchanged: not done, fewer than k counted calls, at most k + 1 decisions, a repair-origin session ends at first feasibility, and the ContextOverflow fit rule.
  - `agent_loop.py` keeps only generation and row assembly. It also uses the worker's close ids for the forced close, so they are encoded exactly as measurement encodes them.
  - **Processes.** Each agent-loop worker process starts `DOPT_AGENT_THREADS` single-threaded harness workers (`asyncio.create_subprocess_exec`, 64 MiB line limit). That is the same count as the old thread pool, so the total stays within the allocation's CPUs.
  - **Worker environment.** `PYTHONNOUSERSITE=1`; inherited `PYTHONPATH`/`PYTHONHOME` removed; `OMP/MKL/OPENBLAS_NUM_THREADS=1` and `PYTHONHASHSEED=0`, the values the bundle's `env.sh` gives measurement; `cwd` = the impl root.
  - fd 1 is moved to stderr inside the worker, so solver or family output cannot corrupt the protocol.
  - `scripts/install_deps.sh` no longer installs scikit-fem into envs/verl.
  - `scripts/b1_stage.sh` now checks `import transfer_queue` in envs/verl and `import dopt_rl.harness_worker` under `$DOPT_PYTHON` (exit 6). Before, it checked `transfer_queue, skfem` in envs/verl.
- **Where this differs from the review's sketch.**
  - The review routed each session to a process by its id. Here a session is bound at its start to the least-loaded worker of its agent-loop process and stays there, since the episode lives in that process. This balances load better than a hash of the id.
  - A worker that dies fails its open sessions, which return no rows. It is restarted at the next session start, and a generation counter keeps a session from reaching a restarted process.
- **Also settled by this change.** The old TODO(confirm) 1 (Ray's per-worker `OMP_NUM_THREADS` inside the agent threads, design_v2 §10 item 12) is settled: the thread variables are now set explicitly in the harness workers.
- **Still on the veRL side.** The reasoning and answer text is decoded in the veRL process with the veRL tokenizer. Measurement's text comes from the vLLM server's detokeniser in another env. This is TODO(confirm) 3, unchanged.

### H-D3. Rollout sampler vs measurement's server defaults: **fixed**
- **Source check.**
  - V1 sends `repetition_penalty=1.0` explicitly (`agent_loop_tq.py:66-72`). veRL builds `SamplingParams` directly (`vllm_async_server.py:661-682`) with no generation-config defaults.
  - Measurement runs vLLM's OpenAI server without `--generation-config` (`dopt_v4_measure_cs1_stage.sh:49`). `dopt/llm.py:81, 99` sends temperature, top_p, top_k and min_p only, so the server fills `repetition_penalty` from `generation_config.json`.
  - design_v2 §6 (L351) requires "the training sampler stays equal to measurement's".
- **Change.** `_generation_defaults(model_path)` reads the snapshot's `GenerationConfig` once (EOS ids and `repetition_penalty`, default 1.0). `_gen` sets `min_p = 0.0` and `repetition_penalty` to that value on every request. The episode header's `sampling` record now carries both.

### H-D4. UCB N carried +1: **fixed**
- **Source check.** design_v2 §2 L117 defines N as the draws over the family's live arms. `log(N)` is evaluated only for visited arms (n ≥ 1), so N ≥ 1 there.
- **Change.** `pool.py` `_ucb_arm`: `N = sum(arm_picks over live arms)`.

### H-D5. Fit length from the veRL config: **fixed**
- **Source check.** Format v2 #4 sets one `MAX_MODEL_LEN` (`dopt/context.py:45`), which `dopt/llm.py` uses. The old loop read `rollout_config.max_model_len`.
- **Change.** The harness worker fits against `dopt.context.MAX_MODEL_LEN`, and `agent_loop.py` sets `self.max_len = MAX_MODEL_LEN` for the actor record. `b1.yaml` keeps 65536 for vLLM.

### Harness review, "checked and consistent": TODO 8
- The review's evidence that `$S/envs/harness` has torch and transformers was checked:
  - torch: `slurm/dopt_toy_run.sh:16-21`;
  - transformers: `slurm/dopt_teacher_check.sh:14`;
  - the bundle pins transformers / tokenizers / jinja2 at that env's versions: `dopt_bundle_build.sh:7, 51-53`.
- The comment in `scripts/build_pool.sh` and README TODO 8 now say so. Only the location of `BASE_RUNS` on trace remains open.

## Files changed
- `dopt_rl/trainer.py`: V-D1, V-D2/H-D1, V-D3, docstring.
- `dopt_rl/agent_loop.py`: rewritten as the veRL side plus the harness-worker client (H-D2, H-D3, H-D5).
- `dopt_rl/harness_worker.py`: new (H-D2).
- `dopt_rl/pool.py`: H-D4.
- `dopt_rl/__init__.py`: module list, version `b1-impl-2`.
- `configs/b1.yaml`: comments only (resolve note, `DOPT_PYTHON` use, `MAX_MODEL_LEN`).
- `scripts/install_deps.sh`: TransferQueue only.
- `scripts/b1_stage.sh`: env checks, comments.
- `scripts/build_pool.sh`: TODO comment settled.
- `README.md`: files table, run layout, inputs, trigger, exit codes, implementation choices, TODO list.

## Remaining TODO(confirm)
1. vLLM 0.29's OpenAI server takes only `repetition_penalty` from `generation_config.json` among the fields `dopt/llm.py` leaves out of a request. vLLM source was not read at this pin.
2. The snapshot's `generation_config.json` lists the EOS ids vLLM stops on (expected `<|im_end|>`, `<|endoftext|>`). There is a fallback to both.
3. `tokenizer.decode(skip_special_tokens=False)` in the veRL process equals the vLLM-detokenised text measurement parses. This matters only for whitespace and special-token edge cases.
4. `ref_adapter.py`: `PeftModel.load_adapter` casts the second adapter to the fp32 base dtype.
5. `trainer.py`: the stored form of `extra_fields` in TransferQueue. Both forms are handled.
6. `trainer.py`: a per-row TensorDict from `kv_batch_get` round-trips through `list_of_dict_to_tensordict` + `kv_batch_put`.
7. `configs/b1.yaml`: Hydra accepts the NEW keys from the primary config.
8. `scripts/build_pool.sh`: where the drc base-on-train episodes land on trace (`BASE_RUNS`).
9. `scripts/b1_stage.sh`: the SFT export's `adapter_config.json` has r 64 / α 32 and the 12 text-tower modules.

## Gemini code review (12-03 ~06:00)

Scope: method and data only.

Source: `analysis/dopt_b1/gemini_impl_review.md`, bugs 1-7 and section 3 items 1-10. Each point was checked against veRL 4f8f090a (local pin; `verl/workers/engine/utils.py`, `verl/utils/seqlen_balancing.py` and `verl/workers/rollout/vllm_rollout/vllm_async_server.py` read at the commit on GitHub), PEFT `peft_model.py` (GitHub main), the harness at cd22e3f, and the snapshot's `generation_config.json` / `tokenizer_config.json` on Orchard. Result: bugs 2, 3 and 7 (= section 3 items 2, 3, 7, 9) are fixed; bug 2 part 3 had no runtime effect and was aligned anyway. Bugs 1, 4, 5 and 6, item 8, and item 10's three changes are rejected with the evidence below. Item 10's overrun note is partly confirmed and left unchanged. `py_compile` is clean on `dopt_rl/*.py`, `bash -n` is clean on `scripts/*.sh`, both yaml files parse. Nothing has run. Version `b1-impl-3`.

### Bug 1 / item 1. `_HarnessPool` startup race: **rejected**
- No await lies between `p.dead = False` (`agent_loop.py:160`) and the write of the `hello` line. `_request` takes the uncontended `wlock` without yielding and writes before its first possible yield (`drain`). The only await before that, `create_subprocess_exec` (155), runs while `p.dead` is still True, so a concurrent `acquire` waits on `p.slock` in `_start`.
- A session that skips `_start` after that point therefore writes `open` after `hello`. The worker answers one request at a time, in order (`harness_worker.py:217-228`). The reader resolves the `hello` future first, so the `_start` task resumes first and sets `close_ids` (171) before the later session resumes and reads it (404). `close_ids` cannot be None at line 404.
- If `hello` fails, the process is killed (168). The reader's `finally` fails every pending future (194-198), so sessions that skipped `_start` end with no rows. That is the same result as with a readiness flag: a startup failure is deterministic (tokenizer or import), so a retry would fail the same way.

### Bug 2 / item 2. The 65536 → 131072 change was incomplete: **confirmed, fixed** (part 3: no runtime effect, aligned)
- **(1) Pair-mode `compute_log_prob`.** The actor's infer budget is `rollout.log_prob_max_token_len_per_gpu` (`engine_workers.py:659-661` → `infer_batch` 441). `prepare_micro_batches` multiplies it by the SP size (`engine/utils.py`). `rearrange_micro_batches` asserts `max_token_len >= max_seq_len` (`seqlen_balancing.py`). With 16384 × 4 = 65536, any pair-mode row longer than 65536 tokens fails. GPG mode never calls it (bypass mode, no KL). **Fix:** `b1.yaml:137` now reads 32768, which equals `actor.ppo_max_token_len_per_gpu`, so the budget is 131072.
- **(2) Pool builder.** `build_pool.sh` passed `--max-model-len 65536`, and `pool.py` defaulted to 65536. `_add_prefixes` drops every prefix that does not fit that length (`pool.py:138-140`), which would remove the T3 128-member prefixes that motivated cd22e3f. **Fix:** `pool.py` now defaults to `dopt.context.MAX_MODEL_LEN` (437-446). `build_pool.sh` no longer passes the flag and logs the value it uses (72). `pool_report.json` already records it.
- **(3) `data.max_prompt_length` 56320 + 9216 = 65536.** This has no runtime effect:
  - V1 stores rows unpadded and never truncates them (`agent_loop_tq.py:183-235`). The `_cap_text_prompt_length` truncation (`agent_loop.py:467-476`) belongs only to the continuous-token builder, which this loop does not use.
  - Every request passes `max_tokens`. That skips the `prompt_length` / `response_length` cap in `vllm_async_server.py` `generate()`, which applies only when no `max_tokens` is given. The value is clamped to the 131072 headroom alone.
  - It was raised to 121856 (`b1.yaml:59`) only so that the sum equals `max_model_len`, as the comment states.
- **Other 65536 occurrences.**
  - In `impl/`, only the history note in `b1.yaml:126` and H-D5 above remain. H-D5's "`b1.yaml` keeps 65536 for vLLM" was superseded at 05:30.
  - Outside `impl/`, `design_v2.md:145, 147, 398` still say 65536. That is design text and was not edited here.

### Bug 3 / item 3. `build_pool.sh` and `DOPT_PYTHON`: **partly confirmed, fixed**
- `records.py:587` runs the LOADBench extractor as `os.environ.get("DOPT_PYTHON", "python")`, and `build_pool.sh` did not set it.
- A missing `python` on trace compute nodes is not established. The v4 runner that produced the teacher episodes (`slurm/dopt_v4_run.sh`) does not set it either.
- The real defect is narrower. The pool's replay re-solve used whatever `python` the submitting shell's PATH holds, and the script notes it may be submitted through the slurm MCP. At RL time the harness workers inherit `DOPT_PYTHON` = the bundle python (b1.yaml `env_vars`), whose packages are pinned to `envs/harness` (`dopt_bundle_build.sh:52`).
- **Fix:** `export DOPT_PYTHON=$PY` (`build_pool.sh:51`). Prefixes are now verified under the interpreter RL uses. A teacher reading that differs under it is cut at that decision, which is the pool's rule.

### Bug 4 / item 4. `ref` adapter dtype: **rejected**
- At 4f8f090a, `_build_lora_module` does not end with `module.to(torch_dtype)`. The base is cast to `model_dtype` (fp32) inside `_build_module` (`transformer_impl.py:336-337`), before `_build_lora_module` is called (598-603). The from_pretrained branch (343-360) casts nothing.
- PEFT's `from_pretrained` builds `default` and then calls the same `load_adapter`. For a new name, `load_adapter` goes through `add_adapter`, then `inject_adapter` (layers created in the base weight's dtype), then `_cast_adapter_dtype(autocast_adapter_dtype=True)`, which casts bf16 to fp32.
- `ref` therefore takes `default`'s path and ends fp32. Two further points:
  - FSDP2's uniform-dtype check covers only trainable parameters.
  - veRL reads only `peft_config["default"]` (`transformer_impl.py:1005`), so `ref`'s `task_type` is never used.
- The `ref_adapter.py` comment now cites this. TODO(confirm) 4 is settled for PEFT ≥ 0.12; the env's PEFT version was not read.

### Bug 5 / item 5. TransferQueue round trip of the branch rows: **rejected**
- **(1) Non-tensor fields.** `_retain_branch_rows` copies a fetched row exactly as veRL's own padding does. `construct_minimal_padding_template` (`padding_utils.py:88-92`) does `value.clone() if tensor else copy.deepcopy(value)` on `source_td[key]` of a `kv_batch_get(...)[0]` row and puts the rows with `list_of_dict_to_tensordict` + `kv_batch_put` (180-201). Whatever form the field has, veRL passes the same one.
- **(2) 3-D position ids.** V1 stores every session's rows through the same `list_of_dict_to_tensordict` call, with the same per-row `(4, L)` position ids (`agent_loop_tq.py:183-235`). That includes the `torch.stack` (dense) case for equal shapes, which every one-row session produces. veRL calls `maybe_fix_3d_position_ids` only after a fetch (`engine_workers.py:284, 322`), never before a put. The fetch side is already fixed here (V-D3).
- TODO(confirm) 6 is settled by this.

### Bug 6 / item 6. `trigger.json` before the deferred save: **rejected**
- The current order is deliberate (`trainer.py:260`). A crash during the save leaves `trigger.json` (gpg) and no checkpoint, so update 1 is redone under the recorded decision.
- Gemini's order opens a worse window. A crash after the save but before `trigger.json` leaves a step-1 checkpoint and no `trigger.json`. The rerun then resumes at step 2, where `_trigger_pending()` is False, so the GPG phase runs to the end without ever writing `trigger.json`. `b1_stage.sh` then exits 8 with no `DONE`.
- The record keeps the numbers the decision was made on.

### Bug 7. Pair-mode round 1 metrics and tie noise: **confirmed, fixed**
- **(1) = item 9.** Round 1's batch holds only update 1's j = 0 rows. `_group_stats` summed r over those rows, so `dopt/groups_with_signal` and `dopt/signal_frac*` reflected branch-call rewards only. **Fix:**
  - `_row_table` carries the session's `G` (from `reward_extra_info`, copied to every row, `agent_loop_tq.py:177-180`).
  - New `_session_stats` computes the group statistics from the stored G and R with the estimator's own rule (G or R differ above `EPS`).
  - `_group_stats(..., session_level=self._first_batch_step)` uses it in round 1 (`trainer.py:139-156, 276-284, 513-515`).
  - These are metrics only. The rate in pair mode is `len(pairs)`, and the sampler is not fed in round 1.
- **(2) = item 7.** `choose_pairs` treated any `d > 0.0` as a preference. design_v2 §9.2 says "tied returns give no preference", and a contrast group is "siblings' returns differ" at `adv.EPS` = 1e-9 (§9.1 rate; `adv.py:90`). A float64 summation residue between equal returns would have become a pair with full weight (SCALE × σ = 35 at m = 0). **Fix:** `pairs.py:75` now requires `d > EPS`, with `EPS` imported from `adv.py`. A local check: R 0.3 vs 0.3 − 1e-16 gives no pair, and 0.5 vs 0.2 gives one.

### Item 8. Decode reasoning / answer in the harness worker: **rejected**
- The premise is wrong. Measurement does not decode with the harness tokenizer. `dopt/llm.py` `_complete` returns the server's `choices[0].text`, and `reply` builds `reasoning` and `answer` from that text. The server is vLLM 0.29 in `envs/kshot` (`dopt_v4_measure_cs1_stage.sh:19, 49`).
- Neither `TOK` (transformers 5.25.1) nor the veRL-side tokenizer is that stack. Moving the decode would not make it "measurement's stack end to end".
- TODO(confirm) 3 stays as worded: `decode` against the vLLM detokeniser.

### Item 10. Config and script cleanups
- **`data.val_batch_size: 4`: rejected.** `validate_config` only warns (`utils/config.py:227-229`). Without it, `trainer_base.py:755` would size the val loader's batch as `len(val_dataset)`, which is the 10^7 virtual length. Kept.
- **Presence / frequency penalties: rejected.** The snapshot's `generation_config.json` (read on Orchard) holds `eos_token_id` [248046, 248044] and temperature 1.0 / top_k 20 / top_p 0.95, and no penalty field. `dopt/llm.py` sends temperature, top_p, top_k and min_p, so measurement runs with repetition_penalty 1.0 and no completion-only penalty. The single request is therefore equivalent to measurement's two requests. TODO(confirm) 1 and 2 are settled, and the `agent_loop.py` comment now records the file's contents.
- **Overrun after an early `</think>` with no EOS: partly confirmed, not changed.**
  - The mechanism is real: one request with `max_tokens = budget + cap` keeps decoding past the 1,024-token answer cap until EOS.
  - It is bounded at 9,024 generated tokens per decision. A decision that exhausts its think budget generates the same 8,000 + 1,024, so the overrun never lengthens an update's slowest decision.
  - Splitting into two requests would add a request to every closed decision, while the waste occurs only when an answer runs past the cap.
- **`setsid -w` in `b1_stage.sh`: rejected.**
  - `chain.sh:30` (`analysis/dopt_sft_recipe/code/chain.sh`) runs the stage as `bash $s`: non-interactive, no `set -m`. The background subshell is therefore in the script's process group and is not a group leader, so `setsid` calls setsid() without forking. `$!` is the trainer's pid, which is also its process-group id, as `kill -- -$TP` needs.
  - Under job control, `-w` would not restore that either: the child's group would differ from `$!`.

### Files changed
- `configs/b1.yaml`: `log_prob_max_token_len_per_gpu` 32768; `max_prompt_length` 121856 (comment states that it has no runtime effect).
- `dopt_rl/pool.py`: `--max-model-len` defaults to `dopt.context.MAX_MODEL_LEN`.
- `scripts/build_pool.sh`: `export DOPT_PYTHON=$PY`; no `--max-model-len 65536`; logs the length used.
- `dopt_rl/pairs.py`: tie threshold `adv.EPS`.
- `dopt_rl/trainer.py`: `G` in the row table; `_session_stats`; round-1 group statistics from session returns; TODO 6 comment replaced by the veRL references.
- `dopt_rl/agent_loop.py`, `dopt_rl/ref_adapter.py`: comments only (TODO 2 and TODO 4 settled).
- `dopt_rl/__init__.py`: version `b1-impl-3`.
- `README.md`: TODO list (1, 2, 4, 6 settled).

### Remaining TODO(confirm)
3. `tokenizer.decode(skip_special_tokens=False)` in the veRL process equals the text of measurement's vLLM server (`envs/kshot`); whitespace and special-token edge cases only.
5. `trainer.py`: the stored form of `extra_fields` in TransferQueue (both forms handled).
7. `configs/b1.yaml`: Hydra accepts the NEW keys from the primary config.
8. `scripts/build_pool.sh`: where the drc base-on-train episodes land on trace (`BASE_RUNS`).
9. `scripts/b1_stage.sh`: the SFT export's `adapter_config.json` has r 64 / α 32 and the 12 text-tower modules.
- 4 holds for PEFT ≥ 0.12; the version in `envs/verl` was not read.

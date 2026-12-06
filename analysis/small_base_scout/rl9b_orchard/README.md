# 9B B1 on Orchard 4 × H100: prepared files (2026-12-05; nothing run, nothing queued)

Coordinator request, 12-05 01:55. The owner decides at 10:00 whether the four Orchard H100s now running the 27B B1 move to
a 9B RL run. These files prepare that layout so that a yes costs no time. Scope: method and data only.

The overlay is written against the Orchard impl as it is now. That impl has estimator c and the mix1 sampler. The md5s of
`/project/community/wxu2/dopt_b1/impl` match the local copy `analysis/dopt_b1/impl` (branch datav4-corpus):
- adv.py 8e341b68
- trainer.py 3333e7d2
- agent_loop.py 605811d2
- pool.py da6a4803
- b1.yaml b1448065
- b1_stage.sh ba4c7e6e
- build_pool.sh a115e0d2

## Where the files are

| what | branch (this folder) | Orchard (copied 12-05 01:52) | trace (copied 01:52) |
|---|---|---|---|
| impl = Orchard `dopt_b1/impl` + 9B overlay | `overlay/` | `/project/community/wxu2/dopt_b1_9b/impl` (MD5SUMS) | `$S/code/b1_9b/impl` |
| harness = commit 55159df's `dopt` (= drc `repo_meas`, md5 context cb17d5d4, llm bd815b8c, cli ccab0f60) | `git archive 55159df dopt` | `/project/community/wxu2/dopt_b1_9b/harness` | `$S/code/b1_9b/harness` |
| merge, train-pool, pool and deploy scripts | `scripts/` | `/project/community/wxu2/dopt_b1_9b/scripts` | `$S/code/b1_9b/scripts` |

`$S` = `/trace/scratch/biosimmlab/wxu2/dopt`. The 27B job's directory `/project/community/wxu2/dopt_b1/impl` was only
read. `scripts/deploy_9b.sh` checks the md5s above and leaves an existing destination as it is. Orchard
`/project/community` is cleaned every two weeks; the sources are on this branch and in `dopt_b1_9b/src`.

## 1. Two-request generation: `overlay/dopt_rl/agent_loop.py` (`agent_loop_two_request.patch`)

- **New kwarg.** `presence_penalty` (default 0), set to 1.5 in `configs/agent_loops_9b.yaml`.
- **Above 0, `_decide2` follows `dopt/llm.py` `LLMActor.reply`.**
  - **Think request:** max_tokens = think budget, stop at `</think>` and `<|im_end|>`.
  - **Answer request:** from P + think + (`</think>` sampled, mask 1 | forced-close ids, mask 0), max_tokens = 1,024, stop
    at `<|im_end|>`.
  - **Penalty:** sent on both requests.
  - **Unchanged:** `<|im_end|>` dropped, another EOS kept, the answer cut at the cap or the first EOS, decode as
    measurement.
  - **Episode header:** `sampling.presence_penalty` 1.5, `think_mode` `forced_close_kshot3` (measurement's value).
- **At 0, the 27B single-request path is untouched.**
- **Stop token outside `token_ids`.** If the server returns the stop token outside `token_ids` (a think request ending
  before the budget with no stop id), the decision is a natural close. `</think>` is appended with mask 1 and log-prob 0,
  and the row carries `dopt.hidden_stop = 1`.
- **Checked:** imports in Orchard `envs/verl`; the agent-loop yaml loads.

## 2. Merge: `scripts/merge_sft_adapter.py`

- **Method.** `W ← bf16(fp32 W + (α/r)·B·A)` on the snapshot's own shards. Keys, shard names, index, config and tokenizer
  files are kept byte for byte. No `generation_config.json` is written; snapshot c2022362 has none.
- **Output.** `<out>/MERGE.json` holds the adapter path and sha1, r, α, scale, modules merged, per-shard sha1 and max |ΔW|.
- **Works for run2/final and run3/final.** Both are r 64 / α 32 on the same 248 modules.
- **Dry run (headers only)** on drc against run2/final: 248 modules map onto 248 snapshot keys with matching shapes;
  scale 0.5.
- **Run on an Orchard CPU node** (snapshot already at `$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c2022362…`):
  ```
  $W/envs/kshot/bin/python -I $W/dopt_b1_9b/scripts/merge_sft_adapter.py --base <snapshot> \
      --adapter <run3/final copied from drc / Drive> --out $W/dopt_b1_9b/merged_run3
  ```
  Expect ~19 GB written and ~12 GB RAM. The adapter has to come from drc first: run2/final is on Drive
  (`drc/home/dopt_9b/run2/final`); run3/final exists when j2968 ends (~05:00 12-06), and its script makes no Drive copy.
- **Round 3, queued 12-05 09:49 (coordinator 09:33): `scripts/merge_run3_orchard.sh`**, Orchard job 181645 (general,
  8 CPUs, 64 GB, no GPU, eligible 2026-12-06 04:00, 10 h).
  - drc `code_r3/dopt9b_eval_r3.sh` (j3058, waiting on run3/DONE) copies run3/final to
    `gdrive:dopt_backup/drc/home/dopt_9b/run3/final` with gbk.sh, then writes `run3/READY` (the adapter sha1).
  - The Orchard job polls READY every 5 min, fetches the adapter to `$W/dopt_b1_9b/adapters/run3/final`, checks the
    sha1, merges into `$W/dopt_b1_9b/merged_run3` (the default `MODEL` / `QWEN38_27B`), and writes
    `merged_run3.SHA1SUMS` beside it.

## 3. `overlay/configs/b1_9b.yaml`: keys that differ from `b1.yaml`

A full copy of b1.yaml. A flattened key-by-key comparison gives exactly these differences:

| key | b1.yaml (27B) | b1_9b.yaml | why |
|---|---|---|---|
| `actor_rollout_ref.rollout.tensor_model_parallel_size` | 4 | 1 | four TP1 replicas, one per GPU |
| `actor_rollout_ref.rollout.temperature` | 0.6 | 1.0 | 9B measurement sampler (top-p .95, top-k 20 unchanged) |
| `actor_rollout_ref.rollout.max_num_seqs` | 128 | 64 | per replica: ~38 GB KV ≈ 1.2 M tokens ≈ 50 sequences at ~23k; 512 sessions / 4 = 128 each |
| `actor_rollout_ref.rollout.agent.agent_loop_config_path` | agent_loops.yaml | agent_loops_9b.yaml | presence 1.5 → two-request decisions |
| `ray_kwargs.ray_init.runtime_env.env_vars.NPY_DISABLE_CPU_FEATURES` | absent | `${oc.env:…,""}` | bundle `env_pinned.sh` numerics in the harness workers |
| `ray_kwargs.ray_init.runtime_env.env_vars.OPENBLAS_CORETYPE` | absent | `${oc.env:…,""}` | same |

Unchanged on purpose (already the requested setting):
- the merged start + fresh LoRA: `model.path` = env `QWEN38_27B`, which `b1_stage_9b.sh` sets to the merged dir;
  `lora_adapter_path` null, r 64, α 128, `lora.merge` true;
- lr 2e-5 constant;
- SP 4 with 32,768 tokens per GPU (= 131,072 per row);
- mini-batch 96 × n 4, 128 prefixes per update;
- `dopt.adv_version` c;
- `gpu_memory_utilization` 0.75;
- `trigger_line_per_day` 0.

**`overlay/scripts/b1_stage_9b.sh`** is b1_stage.sh with these changes:
- defaults under `$W/dopt_b1_9b` (impl, run1, pool_v1_9b, harness, merged_run3);
- `POOL_DREL` = `trace/scratch/dopt/b1/pool_v1_9b`;
- sources the bundle's `env_pinned.sh` after `env.sh` (python_pinned, numerics identical to trace, where the pool is
  built and replay-verified);
- requires `MERGE.json`;
- `--config-name=b1_9b`.

Launch shape (not run):
```
bash /project/community/wxu2/dopt_b1_9b/impl/scripts/b1_stage_9b.sh      # optional: DOPT_B1_9B_MODEL=<merged dir>
```

## 3b. Fixes of 12-05 evening (coordinator's review of this folder; redeployed 23:41 to Orchard and trace)

The first 9B run uses the code path running on the 27B (estimator c, `dopt_gpg`, 3 optimizer steps, 128 × 4, k_calls 2).
Each item below was checked against the files before the change.
- **Checkpoint backup.** The 27B's live stage `dopt_sft/stages/40_b1.sh` (md5 28463ba0) is `b1_stage.sh` plus one line that
  starts `ckpt_backup_loop.sh`; that loop (md5 7b2eb690) writes to the fixed Drive folder `orchard/project/dopt_b1/run1`.
  - `overlay/scripts/ckpt_backup_loop.sh`: the Drive folder is a required 4th argument; a folder under
    `orchard/project/dopt_b1/` is refused.
  - `b1_stage_9b.sh` starts the loop beside the trainer with `orchard/project/dopt_b1_9b/<run>`.
- **First-update advantage scale.** With `S = {}`, `scale_divisors` returns `{}` and `scale_ref` returns `None` (adv.py
  145-155): update 1 would have no per-cell scale-down and no clip. On the first start (no `adv_scale.json`, no
  checkpoint) `b1_stage_9b.sh` writes `run1/adv_scale.json` = the 27B's current `S` (read from
  `dopt_b1/run1/adv_scale.json`), `steps []`, `beta 0.2`, `gain 2.1`. If that file cannot be read it uses
  `configs/adv_scale_seed_27b.json` (the 27B's S after update 22).
- **`bypass_mode: false`.** The trainer recomputes old log-probs (`trainer_base.py` 1652 on; `_step_once` order:
  balance 583, old log-prob 587, advantage 601, update 611), so `ppo_kl` / `clipfrac_mb*` compare trainer with trainer.
  The IS step sits in the stock `_compute_advantage`, which `DoptTrainerSync` replaces, so no IS weights either way.
- **Adam betas [0.9, 0.95].** Key `actor_rollout_ref.actor.optim.betas` (`FSDPOptimizerConfig.betas`,
  `workers/config/optimizer.py:52`, passed to torch AdamW at :333; veRL default [0.9, 0.999]). Source:
  `analysis/dopt_b1/lr_lit.md` L10. lr 2e-5, no warm-up, LoRA r 64 / α 128 unchanged.
- **Launch environment.** `b1_stage_9b.sh` no longer reads `DOPT_B1_RUN`, `DOPT_B1_POOL`, `QWEN38_27B`, `DOPT_B1_IMPL`
  or `DOPT_HARNESS`. The 27B stage exports the first three. Overrides are `DOPT_B1_9B_{RUN,POOL,MODEL,IMPL,HARNESS}`.
  Any of the five paths resolving inside `/project/community/wxu2/dopt_b1/` stops the stage (exit 9).
- **Mini-batch index.** `overlay/dopt_rl/trainer.py`: `_update_actor` writes `<run>/update_mark.json` (the update number)
  before each update. `overlay/dopt_rl/losses.py`: `_mini_batch_index` restarts at 0 when that number changes. The
  27B's 600 s pause rule is used only when the mark cannot be read.

Installed with `scripts/update_overlay_9b.sh` (temp name + mv, MD5SUMS rewritten). Orchard `dopt_b1_9b/scripts/` (job
181645) and the 27B's `dopt_b1/` were not written. md5 (first 8) of the installed files, identical on Orchard and trace:

| file | md5 |
|---|---|
| dopt_rl/agent_loop.py | 38e405ab (unchanged) |
| dopt_rl/losses.py | 7eb47ad1 |
| dopt_rl/trainer.py | 61d54d7c |
| configs/b1_9b.yaml | 2b5584db |
| configs/agent_loops_9b.yaml | 844403cf (unchanged) |
| configs/adv_scale_seed_27b.json | 1b4b814a |
| scripts/b1_stage_9b.sh | 78b6d004 |
| scripts/ckpt_backup_loop.sh | 3db8a119 |

**Stop id in `token_ids` (read, no change).** veRL's server returns `final_res.outputs[0].token_ids`
(`vllm_async_server.py:767`). In vLLM 0.29.0 (kshot site-packages, which `envs/verl` uses):
- `check_stop` tests `request.output_token_ids[-1]` against `stop_token_ids` after the token is appended;
- the scheduler trims only tokens after the stop (`scheduler.py:2283-2285`);
- both detokenizers put the stop id back into `token_ids`; only the text skips it (`detokenizer.py:108-120`).

So the think request's `</think>` or `<|im_end|>` comes back as the last id. The overlay's closed / im_end branches
read it directly, and the `hidden_stop` branch is not expected to fire on this version.

## 4. Train-pool episodes and pool

- **`scripts/trainpool_9b_orchard.sh`**, inside the 4-GPU allocation:
  - four TP1 vLLM servers (kshot env, vLLM 0.29.0) serving the merged dir;
  - one `dopt.cli llm` client over all 200 v4 train problems (T4, T1, T3, T2), CONC 200, sticky least-loaded dispatch;
  - 9B measurement settings (B 40, think 8,000, cap 1,024, T 1.0 / .95 / 20 / presence 1.5), pinned numerics;
  - per-family solver check, then verify, score and Drive relay to `orchard/project/dopt_b1_9b/trainpool`.
  - Method name: `cs3_qwen35_9b_merged` for run3 (cs2 for run2).
- **`scripts/build_pool_9b_trace.sh`**, sbatch on trace:
  - fetches those episodes to `$S/runs/v4_train_sft9b/episodes`;
  - runs the impl's unchanged `build_pool.sh` with `TOK` = the trace snapshot c2022362, `H` = 55159df,
    `IMPL` = the 9B copy (pool.py da6a4803, the trainer's), `OUT` = `$S/b1/pool_v1_9b`;
  - relays to `trace/scratch/dopt/b1/pool_v1_9b`, which `b1_stage_9b.sh` fetches.

**Order after a yes:**
1. merge (Orchard CPU);
2. train-pool episodes (4 GPUs, est. 1.5-2.5 h; not measured);
3. pool build on trace (CPU);
4. `b1_stage_9b.sh`.

Steps 1-2 can use run2/final at once, or wait for run3/final (~05:40 12-06).

## Not verified

1. veRL 4f8f090a with rollout TP 1 on 4 GPUs (hybrid engine). Not run here:
   - building four vLLM replicas;
   - routing a session's requests to one replica by its request id;
   - syncing merged weights to all four.
   The 27B runs one TP4 engine; chain check 180171 ran the 9B on one GPU.
2. SP 4 training of Qwen3.5-9B (FSDP2 + Ulysses). Not run; the 27B runs SP 4, and the 9B ran SP 1. The head counts
   divide by 4 (16 q / 4 kv / 16 linear-k / 32 linear-v).
3. Per-replica memory at `gpu_memory_utilization` 0.75 next to the SP-4 trainer's residue, and the KV size behind
   `max_num_seqs` 64. Arithmetic only.
4. Whether veRL's `generate` returns the `</think>` stop id in `token_ids`. Handled either way; `dopt.hidden_stop` counts
   the second case.
5. `python_pinned` as the harness-worker python under Ray, and whether the two numerics variables reach the harness
   workers. Not run. Orchard-generated pinned episodes replaying bitwise on trace rests on the harness session's
   statement for `env_pinned.sh`; not run for these episodes.
6. Merge: only the dry run has run. The full write is not run.
7. The train-pool run on Orchard: time and KV fill are not measured.
8. The pool build with pool.py da6a4803 (mix1) has not run. The 27B pool_v1 was built with the pre-mix1 pool.py (trace
   copy 9483d87d). The mix1 diff touches only module constants and `DoptPrefixDataset`; `build()` and its helpers are
   identical.
9. The lr and stop rules read the 9B run's own update 1 (`PORT_1GPU.md` §4); no 9B readings exist.

## 5. Train-pool episodes on the owner's Colab G4 (12-06; owner 12-05 ~23:40 via the coordinator)

The role of `trainpool_9b_orchard.sh`, run while drc GPU 4 does the round-3 held-out evaluation. If round 3 fails that
evaluation, the episodes are discarded.

**Layout.**
- vLLM runs on Colab (`colab/colab_side.py`).
- The dopt client and the solvers run on trace (`scripts/trainpool_9b_colab_trace.sh`, j3062 = Slurm 779437, biosimmlab,
  64 CPUs, eligible 2026-12-06 05:20).

**Two additions to the 12-03 pattern (analysis/colab_infra), both needed for this workload.**
- **Keep-alive gateway.** Quick tunnels answer 524 when the origin sends no response within 100 s; 8,000-token think
  requests take minutes. Quick tunnels also cap request bodies at 100 MB and in-flight requests at 200.
  - The gateway (aiohttp, 127.0.0.1:8000) proxies to vLLM and passes fast answers through untouched, including
    `ContextOverflow` 400s.
  - A request vLLM has not answered in 45 s gets status 200 and a space every 15 s, then vLLM's JSON. `dopt/llm.py`
    `json.loads` skips the spaces.
  - Client concurrency is 110.
- **No Drive mount, so no OAuth grant on the runtime.**
  - Trace fetches `run3/final` from Drive (READY sha1 check), then posts it to Colab through the tunnel, together with
    `merge_sft_adapter.py`: 64 MB parts, sha256 per part, sha1 per file.
  - Colab downloads Qwen3.5-9B @c2022362 from the HF hub and merges with the same script as Orchard job 181645.
  - The merged dir's SHA1SUMS is saved as `runs/v4_train_sft9b/merged_run3.colab.SHA1SUMS` for comparison with Orchard's
    `merged_run3.SHA1SUMS`.

**Key handling.** The API key is generated on trace (`colab/colab_ctl.py`) and handed to Colab once through `/dopt/pair`,
which needs the one-time pairing code the cell prints. The key exists only in trace `~/.colab_vllm` (chmod 600) and in the
runtime's memory. vLLM gets it through `VLLM_API_KEY`, never through its argv.

**Settings.** Those of `trainpool_9b_orchard.sh`:
- format v2, B 40, think 8,000 force-closed, cap 1,024, k_recent 3;
- T 1.0 / .95 / 20 / presence 1.5;
- max-model-len 131072, harness 55159df;
- trace numerics (the environment `build_pool.sh` replays in);
- the 200 v4 train problems, seed 0, T4 T1 T3 T2;
- method `cs3_qwen35_9b_merged`.

**Server.** vLLM latest from pip, bf16, prefix caching, max-num-seqs 88 on the 96 GB card.

**Runtime lifetime.** The cell deletes its own runtime (`google.colab.runtime.unassign`) in any of these cases:
- trace posts `/dopt/shutdown` (after the 200 episodes, or when the client gives up);
- nothing has used the server for 60 min;
- no upload arrives within 90 min;
- 60 min after an error.

**After generation.** The trace job runs verify + score, copies everything to `gdrive:dopt_backup/trace/scratch/dopt/runs/v4_train_sft9b`,
then runs `build_pool_9b_trace.sh` with `FETCH=0`. `pool_v1_9b` then goes to `trace/scratch/dopt/b1/pool_v1_9b`, the
Drive path `b1_stage_9b.sh` fetches.

**Notebook.** `dopt_9b_trainpool_colab.ipynb` in the paid account's Drive (Drive id `1_IhHcj8grddQE7gHdRC2eFzpmucwcei_`,
G4 runtime type). Its one cell is `colab/cell.txt`, generated by `make_cell.py` from `colab_side.py` (sha1 a1fe6a19).

### 5b. Head start + hand-over (coordinator 12-06 00:50)

The Colab run is a head start. At the switch, the four Orchard H100s take over every problem that is not finished.

**Weights: one merge, byte-identical everywhere.**
- The first runtime (G4) merges.
- Trace copies that merged dir out (`/dopt/merged`, 256 MB ranges, sha1 per file) to `runs/v4_train_sft9b/merged_run3_colab`.
- Trace uploads it to the second runtime (A100), which serves it as is, and relays it to
  `gdrive:dopt_backup/trace/scratch/dopt/runs/v4_train_sft9b/merged_run3_colab`.
- Orchard job 181645's own merge (`merged_run3`) uses the same script but runs on another CPU and torch. A byte-identical
  result is not expected; compare the two SHA1SUMS at the switch.
- If they differ, the Orchard resume and the RL start both use the Colab merge.

**Two runtimes.** Two notebooks in the paid account (G4 `1_IhHcj8grddQE7gHdRC2eFzpmucwcei_`, A100
`15EBd1PZz8FwAx41Qw5-Ru0KiElQ55HnB`), with the same cell. The client uses the harness's comma-separated `--base-url`,
which sends each decision to the least-loaded runtime by vLLM `/metrics`. The trace job restarts the client when the
set of serving runtimes changes; the per-decision checkpoints resume.

**Finished count.** `colab/count_finished.py` and the Orchard script both use the harness's rule: a footer without
`failed`. Before this change, failed episode files counted as finished.

**Hand-over (the coordinator runs the switch).**
1. trace: `touch /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_sft9b/HANDOVER`. Within ~5 min the job does all of:
   - stops the client (SIGTERM; each `<episode>.jsonl.partial` holds the decisions made so far);
   - copies the episodes and checkpoints to Drive;
   - deletes both Colab runtimes;
   - writes `HANDOVER_DONE` (JSON with the finished / failed / partial counts and the Drive paths).
2. Orchard: `diff <(rclone cat gdrive:dopt_backup/trace/scratch/dopt/runs/v4_train_sft9b/merged_run3.colab.SHA1SUMS | sort -k2) <(sort -k2 $R9/merged_run3.SHA1SUMS)`.
3. Orchard, inside the 4-GPU allocation:
   `MODEL=$R9/merged_run3_colab MODEL_SRC=gdrive:dopt_backup/trace/scratch/dopt/runs/v4_train_sft9b/merged_run3_colab MODEL_SUMS_SRC=gdrive:dopt_backup/trace/scratch/dopt/runs/v4_train_sft9b/merged_run3.colab.SHA1SUMS HANDOVER_SRC=gdrive:dopt_backup/trace/scratch/dopt/runs/v4_train_sft9b/episodes bash $R9/scripts/trainpool_9b_orchard.sh`.
   - If step 2 shows no difference, drop the three `MODEL*` variables; the script then uses `$R9/merged_run3`.
   - The script fetches the model and the episodes and checks the model's sha1s.
   - It skips finished episodes, resumes the checkpoints, reruns failed ones, then verifies and scores all 200.
   - It relays to `orchard/project/dopt_b1_9b/trainpool`.
4. trace: `sbatch --qos=normal $S/code/b1_9b/scripts/build_pool_9b_trace.sh`. It fetches those episodes and builds
   `pool_v1_9b`, then relays it to `trace/scratch/dopt/b1/pool_v1_9b`.
5. RL: `DOPT_B1_9B_MODEL=<the MODEL of step 3> bash $R9/impl/scripts/b1_stage_9b.sh`.

# B1 implementation: `dopt_rl` on veRL 4f8f090a

Scope: method and data only.

This package implements `analysis/dopt_b1/design_v2.md`: learner RL on short dopt continuations (k = 2 counted calls) from replayed decision prefixes. It includes the P7 fallback that design_v2 §9 prespecifies. The code started from `analysis/dopt_b1/skeleton/`. It uses the harness (`dopt`, format v2, branch `claude/confident-hodgkin-3ec799`) through its own functions: `Episode.from_log`, `fit_messages`, `render_ids`, `context_record`, `Episode.step_reply`, `dopt.replay.verify` and `dopt.cli._episode_files`. During training these run under the solver bundle's python, the library stack measurement renders and solves with (`dopt_rl/harness_worker.py`).

Nothing here has run yet.

## Files

| Path | Content |
|---|---|
| `dopt_rl/agent_loop.py` | `DoptB1AgentLoop(AgentLoopBase)`: the veRL side of a session. Generation is one request with a forced close at 8,000 thinking tokens (sampler T / top-p / top-k from the config, min_p 0 and the snapshot's generation-config repetition_penalty, as measurement's server applies them), and the close ids get mask 0. It returns one `AgentLoopOutput` per decision. Every harness step goes to a harness worker process (below) |
| `dopt_rl/harness_worker.py` | the harness side of a session, under the solver bundle's python (`$DOPT_PYTHON`), the stack measurement renders and solves with: restore (`Episode.from_log(..., resolve=False, branch=True)`), `fit_messages` against think budget + answer cap + close ids with `render_ids` (format v2 rule), `step_reply` (the solve), the per-call reward, the end-state fit and the uid-keyed lean episode log. JSON lines over stdin / stdout; `DOPT_AGENT_THREADS` single-threaded workers per agent-loop worker, a session bound to the least-loaded one |
| `dopt_rl/reward.py` | §4: violation as a sum of log1p terms, held state, family units, the fixed scale s_P, `call_reward`, `session_returns` |
| `dopt_rl/adv.py` | §5: `dopt_b1_advantages` (G on every row, R at j = 0, validity centred per index) and the registered `dopt_b1` estimator |
| `dopt_rl/pairs.py` | §9.2–9.5: the pair rule (one pair per prefix draw, chosen valid, branch decisions differ, greatest strictly positive R difference) and the coefficients A_c = 70·σ(−m) + 1, A_r = −70·σ(−m) |
| `dopt_rl/pool.py` | §1–2: the pool builder CLI (trace, CPU; replay re-solve, the `rows.py` cut rule, the header-settings filter, the fit check) and `DoptPrefixDataset` (family round robin, scale-free UCB, retirements, learner prefixes, `state_dict` / `load_state_dict`) |
| `dopt_rl/ref_adapter.py` | §9.5 item 1: loads the SFT export a second time as the frozen adapter `ref`; veRL's `disable_adapter` switches to it. Pair mode only |
| `dopt_rl/trainer.py` | `DoptTrainerSync(PPOTrainerSync)` with GPG mode and pair mode, the trigger, `DoptTaskRunner`, and the hydra `main` |
| `configs/b1.yaml` | every veRL override (sync V1, colocated TP4 vLLM with sleep mode, FSDP2 + SP4, LoRA-only checkpoints, gpg + bypass, the `dopt:` keys) |
| `configs/agent_loops.yaml` | agent-loop registration (`k_calls 2`, `answer_cap 1024`, `log_dir`) |
| `scripts/build_pool.sh` | trace CPU job that builds the pool and copies it to Drive |
| `scripts/b1_stage.sh` | Orchard chain stage: environment, launch, phases, resume, exit codes |
| `scripts/install_deps.sh` | adds TransferQueue==0.1.11 to `envs/verl`, with every installed package pinned (the harness runs under the bundle python, so nothing of it is installed in `envs/verl`) |

## What runs where

1. **trace (CPU).**
   - Copy `impl/` to `/trace/home/wxu2/dopt/b1/impl` (LF line endings; strip CR if the copy adds them).
   - Run `mkdir -p /trace/scratch/biosimmlab/wxu2/dopt/b1/logs`, then `sbatch --qos=normal scripts/build_pool.sh`.
   - The job reads the v4 train problems (`$V4/<FAM>/train.jsonl`), the teacher run roots (`$R/teacher_<FAM>`) and, optionally, `BASE_RUNS`.
   - It re-solves every call of every episode, renders each candidate prefix once, and writes `$S/b1/pool_v1/`. It then copies that directory to `gdrive:dopt_backup/trace/scratch/dopt/b1/pool_v1` with `gbk.sh keep`.
2. **Orchard login node.**
   - Run `bash scripts/install_deps.sh` once; it needs PyPI.
   - Copy `impl/` to `/project/community/wxu2/dopt_b1/impl`.
   - Fetch the pool directory from Drive into `/project/community/wxu2/dopt_b1/pool_v1` and check it against `pool.sha1`.
   - Install `scripts/b1_stage.sh` as `<chain dir>/stages/<NN>_b1.sh` by temp name + `mv`. Set `CHAIN_DIR` if the chain is not `dopt_sft`.
3. **Orchard compute (chain job, advanced, 4 H100).**
   - `b1_stage.sh` sources the solver bundle (`$W/dopt/solvers/env.sh`) and sets `PYTHONPATH=<harness>:<impl>`.
   - It caps the harness workers at `DOPT_AGENT_THREADS = max(1, (CPUs − 16)/16)` per agent-loop worker and launches `python -m dopt_rl.trainer --config-path=<impl>/configs --config-name=b1`.
   - veRL starts its own Ray cluster (`ray_kwargs.ray_init`, per-job `_temp_dir`); there is no torchrun.
   - Renders, solver calls and rewards run in harness worker processes under the bundle python (`$DOPT_PYTHON`, with `OMP/MKL/OPENBLAS_NUM_THREADS=1` and `PYTHONHASHSEED=0` as the bundle's `env.sh` sets them for measurement), started by the agent-loop workers, on the allocation's CPUs.

## Inputs

| Input | Orchard path |
|---|---|
| harness checkout, format v2 | `/project/community/wxu2/dopt/repo/harness` (deployed by the harness session) |
| solver bundle | `/project/community/wxu2/dopt/solvers` (`env.sh`) |
| model | `/project/community/wxu2/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| cold-start adapter | `/project/community/wxu2/dopt_sft/run1/adapter` (PEFT export, r 64 / α 32) |
| prefix pool | `/project/community/wxu2/dopt_b1/pool_v1/{pool.jsonl, episodes/}` (entry `log` paths are relative to it) |
| env | `/project/community/wxu2/envs/verl` + TransferQueue 0.1.11 (veRL side); the bundle python `$DOPT_PYTHON` (harness side) |

Overrides by environment variable: `DOPT_B1_IMPL`, `DOPT_B1_RUN`, `DOPT_B1_POOL`, `ADAPTER`, `QWEN38_27B`, `DOPT_HARNESS`, `DOPT_SOLVER_BUNDLE`, `VENV`, `CHAIN_DIR`.

## Outputs (`RUN = /project/community/wxu2/dopt_b1/run1`)

| Path | Content |
|---|---|
| `LOG.txt`, `logs/train_{gpg,pair}.log` | stage log; veRL console metrics per update |
| `trigger.json` | update 1's decision: contrast groups, elapsed minutes, rate per day, mode |
| `fallback/update1_branch_rows.pt` | every branch row (j = 0) of update 1 with all stored fields (ids, masks, rollout log-probs, extra fields with R / u / action / parent), kept before the zero-advantage filter |
| `fallback/sampler_after_update1.pt` | sampler state after update 1 (pair mode starts from it) |
| `ckpt_gpg/`, `ckpt_pair/` | `global_step_N/actor` (LoRA + Adam, `save_lora_only`, 2 kept), `global_step_N/data.pt` (dataloader + sampler state), `latest_checkpointed_iteration.txt` |
| `rollouts_{gpg,pair}/stepNNNNN/<uid>__s<k>.jsonl` | lean episode log of every session; learner prefixes are restored from these |
| `DONE` | the run reached `trainer.total_training_steps` |

Per-update metrics (prefix `dopt/`):
- `groups`, `groups_with_signal`, `signal_frac` (overall, per family, per phase);
- `contrast_groups_per_day`, `update_minutes`;
- `rows_total`, `rows_trained`, `update_skipped`;
- `think_end/{closed,budget,im_end}`, `cached_tokens_mean`, `prompt_len_mean`;
- pool counts `dopt_pool/*`;
- in pair mode: `pairs`, `pair_steps`, `pair_margin_mean`, `pair_sigma_mean`, `pair_rho_{chosen,rejected}_mean`.

The stock veRL timings are logged as well: `timing_s/gen`, `old_log_prob`, `ref`, `update_actor`, `update_weights` (plus `update_weights_resync` at update 1 when GPG continues).

## The trigger (design_v2 §9.1)

- **Rate.** At the end of GPG update 1, the trainer computes rate = 1,440 × solver-return contrast groups / elapsed update minutes.
  - A contrast group is a prefix group whose siblings' G or R differ. A difference in validity alone does not count.
  - Elapsed time runs from `on_step_begin` through the weight sync. The checkpoint write, under a minute, is excluded.
- **Line.** `dopt.trigger_line_per_day = 2000`.
- **At or above the line:** `trigger.json` gets mode `gpg`. The replicas are put to sleep, update 1's deferred checkpoint is saved, the weights are synced again, and GPG continues in the same process. (The save is deferred until the decision, which comes after the stock weight sync has woken vLLM; saving with vLLM awake would load the fp32 offloaded base next to ~72 GB of vLLM memory per GPU.)
- **Below the line:**
  - `trigger.json` gets mode `pair`. The branch rows and the sampler state are already on disk.
  - Update 1's GPG step is not saved, and the GPG process ends after the step.
  - `b1_stage.sh` then starts pair mode:
    - a fresh process from the SFT export, with a new optimiser and `optim.lr = 1.2e-4`;
    - `external_lib = dopt_rl.ref_adapter`;
    - `ckpt_pair/` and `rollouts_pair/`.
  - Round 1 trains on update 1's kept branch rows, which were sampled from the SFT policy. Later rounds generate four siblings per prefix.
  - Each chunk of up to 64 pairs runs in this order: ref pass (T = 1), detached actor pass (T = 1), coefficients, one optimizer step.
  - The first chunk reuses the reference values as "old", because the actor equals the SFT adapter there.
- **Fixed before launch:** margin scale 70, NLL weight 1, 64 pairs per step and lr 1.2e-4 (§9.4).

## Resume

- Re-run the stage. veRL resumes from `ckpt_<phase>/latest_checkpointed_iteration.txt` (`resume_mode auto`), and that restores the LoRA weights, Adam state and `data.pt`.
- `data.pt` carries the sampler: arm statistics, retirements, RNG and learner prefixes.
- `trigger.json` picks the phase:
  - absent or `gpg`: the GPG phase;
  - `pair`: the pair phase directly.
- **A crash during update 1 before the decision** leaves no checkpoint (the save is deferred), so update 1 is redone from scratch.
- **The chain's time limit:** `chain.sh` touches `$CHAIN_DIR/USR1` and the stage stops the trainer with exit 75. `chain.sh` marks every non-zero exit as `.failed`, so remove `stages/<NN>_b1.failed` before the next chain job picks the stage up again.
- `DONE` makes the stage a no-op.

Exit codes of `b1_stage.sh`:

| Code | Meaning |
|---|---|
| 0 | finished |
| 2 | solver bundle missing |
| 3 | harness checkout without format v2 |
| 4 | SFT adapter missing |
| 5 | pool missing |
| 6 | veRL env lacks TransferQueue, or the bundle python cannot import `dopt_rl.harness_worker` |
| 7 | trainer failed |
| 8 | GPG ended at the trigger step without `trigger.json` |
| 75 | stopped at the time limit (resumable) |

## Implementation choices not fixed by design_v2

- **No surviving row in a GPG update.** When no row has |A| > 1e-12, one row is kept so the pipeline stays valid, and the optimizer step is skipped. An Adam step on a zero gradient would still move the weights through its moments.
- **A pair-mode round with no pair.** It takes no optimizer step either.
- **Failed sessions.** A session whose harness or endpoint call raises returns no rows. The group keeps its other siblings. A prefix whose draw returns no rows at all is retired for good (§2).
- **Harness worker routing.** A session is bound at its start to the agent-loop worker's least-loaded harness worker and stays there, since the episode lives in that process. A worker that dies fails its open sessions (no rows) and is restarted at the next session start.
- **EOS before `</think>`.** Only an `<|im_end|>` sampled before `</think>` is dropped. Another EOS id stays as a sampled think token. Both follow `dopt/llm.py` (`tids[:-1]` only for `<|im_end|>`).
- **Not built:** the optional eight-sibling collectors on drc / Orchard general (§9.2). Pair mode collects four siblings per prefix on the training node.

## TODO(confirm)

Each item below could not be confirmed from source:

1. Settled 12-03 (REVIEW_LOG, Gemini code review): the snapshot's `generation_config.json` holds only temperature 1.0 / top_k 20 / top_p 0.95 besides token ids, all of which `dopt/llm.py` sends explicitly, and no penalty field, so measurement runs with repetition_penalty 1.0 whichever fields vLLM 0.29 takes from the file.
2. Settled 12-03: `generation_config.json` lists `eos_token_id` [248046 `<|im_end|>`, 248044 `<|endoftext|>`].
3. `agent_loop.py`: `tokenizer.decode(skip_special_tokens=False)` gives the same text as the vLLM detokenisation that measurement parses. This matters only in whitespace and special-token edge cases.
4. Settled 12-03 from source (veRL `transformer_impl.py:336-360`, PEFT `peft_model.py` load_adapter / add_adapter): `ref` takes `default`'s load path and dtype (fp32). Holds for PEFT >= 0.12 (`autocast_adapter_dtype`); the env's PEFT version was not read.
5. `trainer.py`: the stored form of `extra_fields` in TransferQueue. Both the `.tolist()` and the iteration forms are handled.
6. Settled 12-03: the round trip is veRL's own (`padding_utils.py:88-92, 180-201`; `agent_loop_tq.py:183-235`).
7. `configs/b1.yaml`: Hydra accepts the NEW keys from the primary config at composition: `dopt:`, `data.dopt_*`, `ray_init._temp_dir`, `runtime_env.env_vars`, `enable_sleep_mode`, `save_lora_only`. If it refuses one, prefix it with `+` on the command line.
8. `scripts/build_pool.sh`: where the drc base-on-train episodes land on trace (`BASE_RUNS`). (`$S/envs/harness` has torch, `slurm/dopt_toy_run.sh:16-21`, and transformers, `slurm/dopt_teacher_check.sh:14`; the bundle's transformers / tokenizers / jinja2 are pinned to that env's versions, `slurm/dopt_bundle_build.sh:7, 52-53`.)
9. `scripts/b1_stage.sh`: the SFT export's `adapter_config.json` has r 64 / α 32 and the 12 text-tower modules (design_v2 §10 item 6). The stage logs these values at start.

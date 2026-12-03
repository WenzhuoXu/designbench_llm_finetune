# dopt: episode harness, score, comparators and cold-start rows

This package implements:
- `analysis/scope_20261202/spec_v1.md` §3–6, together with §10, which overrides §1–8;
- `analysis/scope_20261202/coldstart_format_v1.md`.

One code path, `Episode`, serves the student LLM, the teacher, the gates and the references. Every actor is therefore charged the same way, and every episode has the same log format.

## Run

```bash
python -m dopt.cli make-problems --family toy_truss2d --n 24 --out problems.jsonl
python -m dopt.cli run     --problems problems.jsonl --methods uniform,greedy,phi_select,evo,cmaes,nsga2,turbo --seeds 3 --out EP
python -m dopt.cli llm     --problems problems.jsonl --base-url http://HOST:8000/v1 --model Qwen/Qwen3.8-27B --tokenizer TOK --out EP
python -m dopt.cli teacher --problems problems.jsonl --tokenizer TOK --effort high --out EP     # key: ~/.openrouter_key
python -m dopt.cli verify  --episodes EP --problems problems.jsonl --out verify.json
python -m dopt.cli score   --episodes EP --out summary.json --plot s_curves.png
python -m dopt.cli rows    --episodes EP --problems problems.jsonl --tokenizer TOK --out rows.jsonl
```

- **`TOK`** is the Qwen3.8-27B tokenizer at snapshot `1d4bf0f2`. On trace it is at `/trace/scratch/biosimmlab/wxu2/dopt/hf/Qwen3.8-27B-tok`.
- **Compute.** CPU work runs on trace (spec §9).
  - `slurm/dopt_toy_run.sh` runs the comparators. Outputs go to `/trace/scratch/biosimmlab/wxu2/dopt/runs/harness/<run>`; every job keeps conda, pip and XDG caches under `.../dopt/cache/`, never in `/trace/home`.
  - `slurm/dopt_teacher_check.sh` checks the teacher endpoint.
  - Code is in `/trace/home/wxu2/dopt/repo/harness`. The env is on scratch, linked as `/trace/home/wxu2/dopt/envs/harness`.
- **Optional flags.**
  - `--think-budget` overrides the record's `think_budget_tokens` for a run.
  - `--max-new-calls` bounds a run to a short continuation.
  - `--archive` enables exact-match archive answers.

## A family (`DesignEnv`, spec §3)

A family implements `load, grammar, apply, solve, render, key` as in the spec. It also provides three helpers:
- `describe(design)`: a native printout of a design.
- `legal_edits(design, rng)`: a finite list of single native edits. The gates draw from it.
- `vector_space / to_vector / from_vector`: the full vector the references search over.

Rules:
- Designs must be JSON-serialisable.
- Families override `apply_edit`. The base `apply` makes bundles all-or-nothing and reports every element's state in the refusal.
- `apply` executes the written values exactly or refuses. It never clips, snaps or normalises (format §4). A family that needs grid values states the grid in its grammar and refuses off-grid values.
- Constraint margins use one normalisation, relative to |limit| (spec §10).

Register a family in `dopt/families/__init__.py`.

## Prompt (one shared function, format §1)

`context.build_messages(ep, k)` builds the message list:

- **Order:** `[system, user_0, (assistant_i, user_i)*]`.
- **system:**
  - the brief, objective and constraints;
  - the native grammar;
  - the call-counting rules;
  - the only output-format instruction: think, then a rationale, then one `ACTION:` line, then one `PARENT: #id` line with nothing after it.
- **user_0:** the supplied designs with their readings, the call-0 incumbent and the budget.
- **assistant_i:** content only. It is the rationale verbatim plus the canonical ACTION and PARENT lines. Actions are re-rendered with their exact written values.
- **user_i:** the solver's reply, in the user role.
  - It is the full native printout for the last k decisions and for the incumbent's decision.
  - It is a one-line index entry for older decisions.
  - The last user turn also carries the current design, the incumbent and the remaining budget.
- **Rules:**
  - No tools and no `tool_calls`.
  - Past thinking is never present.

`context.render_ids(tok, messages)` renders the prompt with `apply_chat_template(..., tokenize=True, add_generation_prompt=True, preserve_thinking=False)`. `enable_thinking` and `reasoning_effort` stay unset. The same function serves the teacher rows, measurement, the base comparator and RL. `fit_messages` takes the largest k ≤ `k_recent` (default 3) for which prompt + think budget + answer cap fits the serving length. The k used is stored with the request.

## Actors

**Student (`llm.py`, the kshot3 form).**
- The prompt ids come from `render_ids` on the client.
- `/v1/completions` samples up to the thinking budget (default 8,000), stopping at the `</think>` id.
- The answer continues from token ids: the sampled `</think>`, or the forced close ids of `"\n</think>\n\n"` (weight 0 in training). It is capped at `answer_cap` (default 1,024).
- `think_end` is `closed`, `budget` or `im_end`.
- Exact token ids are logged.

**Teacher (`teacher.py`).**
- Model: `deepseek/deepseek-v4.1-flash-1017` on OpenRouter.
- Provider: pinned (default `deepinfra/fp8`, native fp8; the first-party `deepseek` endpoint is excluded by the OpenRouter account's data policy), with `allow_fallbacks: false` and `require_parameters: true`.
- No tools; `transforms: []`.
- Sampling: T 1.0, top_p 1.0, max_tokens ≥ 32k. Reasoning effort is set per run.
- The messages sent are the stored `messages_j`.
- Acceptance (`accept.py`). A draw is accepted only if all of these hold:
  - finish_reason is `stop`;
  - reasoning is non-empty plain text;
  - the content parses exactly and the PARENT exists;
  - there are no think tags or Qwen special-token strings;
  - there is no language mixing and no self-naming;
  - Qwen-token reasoning ≤ the think budget, and the answer ≤ the answer cap.
- A rejected draw gets one free redraw at the same prefix. If no draw is accepted, the latest draw that parses is executed without a row. If neither parses, the decision is a format refusal and is charged one call.
- The API key is read from the key file only and never stored.

**Endpoint failures.** For both actors, endpoint failures and context overflow end the episode as `failed`. The episode is logged, not scored, and the CLI reruns it.

## Call accounting

| outcome kind | charged | when |
|---|---|---|
| `solve` | 1 | design evaluated live |
| `divergence` | 1 | solver returned a failure (e.g. mechanism) |
| `archive` | 1 | exact match on key, solver name/version/settings and scenario; provenance kept in the node |
| `refused` | 1 | unknown parent, verb, arity, type or range; apply refusal; any refused bundle element |
| `malformed` | 1 | the answer does not parse exactly; for the teacher, a format refusal after the redraw |
| `unfinished` | 1 | a student reply record without an answer phase |
| `revisit` | 0 | the edit reproduces a design already in the tree; its stored reading is returned |
| `stop` | 0 | programmatic only (a gate at a local optimum); an LLM reply `ACTION: STOP` is malformed (format v2) |

- Choosing any existing design as `PARENT` is free.
- Comparator probes and discarded siblings are ordinary `solve` calls.
- An episode runs until B calls are used or until 3·B decisions (format v2: no STOP reply). The score carries the incumbent forward to B.

## Episode log (JSONL, one episode per file)

1. **`header`** has these fields:
   - `episode_id, harness, problem_id, family, split, method`;
   - `actor`: model, checkpoint and sampling, or teacher request parameters, or comparator params and tuning provenance;
   - `seed, budget_B, think_budget_tokens, context_cfg, max_decisions, solver`;
   - `archive`: path and sha256;
   - `problem`: the full record. The log is never shown to an actor;
   - `problem_sha, branch, created`.
2. **`supplied`**: one record for `#0` and one for each shared prior evaluation.
3. **`decision`**, one per decision in order, with these fields:
   - `t, actor`;
   - `context`: `{hash, messages, k_used, prompt_len}`. This is the stored request and the row prefix;
   - `reply`:
     - student: `reasoning, answer, think_end, think_tokens, think_budget, forced_close, finish_reason, prompt_tokens, answer_tokens, token_ids {think, close, answer}, ids_method, usage, latency_s, seed`;
     - teacher: `draws[]`, each with `provider, model, id, finish_reason, usage` (including cost), `reasoning, reasoning_types, content, think_qwen_tokens, answer_qwen_tokens, latency_s`; plus `request_params, answer_cap, special_strings, cost`;
   - `parsed`, `shown` (the assistant turn later prompts carry), `accepted, executed_draw, verdicts`;
   - `eligible`: true only for an accepted teacher draw that was applied and produced a design new to the episode;
   - `outcome`: `kind, charged, call, node, parent, action, action_text, reason`;
   - `node`: the new design node, or null;
   - `incumbent, remaining, wall_s`.
4. **`footer`**: `ledger, stopped, stop_reason, failed, incumbent, incumbent_objective, score, wall_s, solver_s`.

## Replay, branching, continuations

**`replay.verify`** checks:
- the header problem against the problems file;
- the supplied designs, re-solved live;
- every LLM decision's stored request against a prompt rebuilt from the state, with the same `k_used`;
- a re-run of each logged reply, action or design through a fresh `Episode`, with every call re-solved live;
- archive answers, against the archive named in the header.

It compares kind, charge, call index, node, parent, refusal text, design key, objective, constraint values, feasibility, failure, ledger and score.

**Branching.** `Episode.from_log(records, env, upto=t, branch=True, actor=...)` restores the prefix from logged results. The new episode gets a fresh id and records `{from_episode, at_decision}`.

**Continuations.** `run_llm_episode(ep, actor, max_new_calls=k)` runs a short continuation from that prefix. Decision seeds are keyed by episode id, so siblings never share seeds.

## Cold-start rows (`rows.py`, format §5–9)

Each row is one kept, eligible teacher decision:

- **Fields:**
  - `messages` = the stored `messages_j` + `{assistant, reasoning_content, content}`;
  - `supervise: token_ids`;
  - `prompt_ids` = `render_ids(stored messages)`;
  - `completion_ids` = `encode(reasoning.strip()+'\n</think>\n\n'+content.strip()+'<|im_end|>')`;
  - `mask` all 1;
  - `phase`: `repair` or `improve`;
  - `domain` = the family;
  - group and source fields.
- **Split:** rows come from `split == 'train'` only.
- **Replay:** episodes are replay-verified and truncated at the first mismatched decision.
- **Selection** uses solver quantities only:
  - In episodes that reach feasibility, or that improve the best feasible objective over call 0, every eligible decision is kept.
  - In all other episodes, only eligible decisions that raised the best raw worst-margin (before feasibility) or the incumbent objective (after it) are kept.
- **Balance:**
  - equal row quotas per family;
  - first episodes of every problem before any second ones;
  - an optional cap per source group.

## Score (spec §5)

q_j is computed for the best feasible design held after j counted calls. Supplied designs are held from call 0.
- q_j is 0 while no design is feasible.
- It is 0.5 at feasibility.
- It is 0.5 + 0.5·f, where f is the clipped fraction from the `ordinary` to the `better` witness.

S(P) = 0.7·mean(q_1..q_P) + 0.3·q_P, reported at P = 20 and P = B. Early stops carry q forward. Aggregation runs seeds → problems → families, with families weighted equally.

Also reported:
- feasible rate;
- a per-problem table: objective at B, witnesses, violations, calls to first feasibility;
- the family median of objective / ordinary witness;
- failed episodes per method;
- ledger counts;
- wall and solver time;
- tuning provenance.

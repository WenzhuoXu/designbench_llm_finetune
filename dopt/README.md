# dopt — episode harness, score and comparators

Implements `analysis/scope_20261202/spec_v1.md` §3–6 (frozen 2026-12-02). One code
path (`Episode`) serves the LLM, the gates and the references, so every actor is
charged the same way and every episode has the same log format.

## Run

```bash
python -m dopt.cli make-problems --family toy_truss2d --n 24 --out problems.jsonl
python -m dopt.cli run    --problems problems.jsonl --methods uniform,greedy,phi_select,evo,cmaes,nsga2,turbo --seeds 3 --out EP
python -m dopt.cli llm    --problems problems.jsonl --base-url http://HOST:8000/v1 --model Qwen/Qwen3.8-27B --out EP
python -m dopt.cli verify --episodes EP --out verify.json
python -m dopt.cli score  --episodes EP --out summary.json --plot s_curves.png
```

CPU job on trace (spec §9): `slurm/dopt_toy_run.sh` (code in `/trace/home/wxu2/dopt/repo/harness`,
env on scratch, linked as `/trace/home/wxu2/dopt/envs/harness`). `verify --problems` also checks each
log's problem against the problems file; `run/llm --archive` enables exact-match archive answers.

## A family (`DesignEnv`, spec §3)

`load, grammar, apply, solve, render, key` as in the spec, plus three helpers:
`describe(design)` (native printout of a design), `legal_edits(design, rng)`
(finite list of single native edits; the gates draw from it) and
`vector_space / to_vector / from_vector` (the references' full vector).
Designs must be JSON-serialisable; the toy family stores the complete solver
input in the design so `solve` is a pure function of it. Families override
`apply_edit`; the base `apply` makes bundles all-or-nothing and reports every
element's state in the refusal. Register a family in `dopt/families/__init__.py`.

## Reply contract (spec §4, §10)

```
<thinking, force-closed at think_budget_tokens (default 8,000)>
<rationale>
ACTION: VERB(args) | BUNDLE[VERB(...); VERB(...)] | STOP
PARENT: #id
```

The LLM actor (`llm.py`) uses the kshot3 form over the vLLM HTTP API: the chat
prompt is rendered to ids with `/tokenize`; `/v1/completions` samples up to the
budget, stopping at the `</think>` id; the answer is continued from token ids
(prompt + thinking + the sampled `</think>`, or the forced close ids of
`"\n</think>\n\n"`), never from retokenised text. `think_end` is `closed`,
`budget` or `im_end`. Endpoint errors and context overflow are not the model's
calls: the episode ends as `failed` (logged, not scored, rerun by the CLI).
Every constraint margin uses one normalisation, relative to |limit| (§10).

## Call accounting

| outcome kind | charged | when |
|---|---|---|
| `solve` | 1 | design evaluated live |
| `divergence` | 1 | solver returned a failure (e.g. mechanism) |
| `archive` | 1 | exact match of key, solver name/version/settings and scenario in the archive; provenance in the node |
| `refused` | 1 | unknown parent, verb, arity, type or range; apply refusal; any refused bundle element |
| `unfinished` | 1 | a reply record without an answer phase (the forced close makes this rare) |
| `malformed` | 1 | no `ACTION:`, no `PARENT:`, or no rationale in the answer |
| `revisit` | 0 | the edit reproduces a design already in the tree; its stored reading is returned |
| `stop` | 0 | `ACTION: STOP`; the score carries the incumbent forward |

Choosing any existing design as `PARENT` is free. Comparator probes and
discarded siblings are ordinary `solve` calls. The episode runs until B calls are
used, STOP, or 3·B decisions (bounds free revisits).

## Episode log (JSONL, one record per line, one episode per file)

1. `header`: `episode_id, harness, problem_id, family, split, method, actor`
   (model, checkpoint, sampling, or comparator params and tuning provenance),
   `seed, budget_B, think_budget_tokens, context_cfg, max_decisions, solver,
   problem` (the full record, witnesses included — the log is never shown to an
   actor), `problem_sha, branch` (`{from_episode, at_decision}` for a branch),
   `created`.
2. `supplied` × (1 + k): `node` = `#0` and the shared prior evaluations.
3. `decision` × T, in order:
   - `t, actor`
   - `context`: `{hash, messages}`, the exact prompt (LLM decisions; null for
     comparators). Past thinking is never in it.
   - `reply`: `reasoning` (archived thinking), `answer`, `think_end`,
     `think_tokens, think_budget, forced_close, finish_reason` (answer phase),
     `prompt_tokens, answer_tokens, token_ids {think, close, answer}` (exact ids;
     close ids carry loss mask 0 in training), `ids_method, usage, latency_s,
     seed` (per episode id and decision, so branches never share seeds).
   - `parsed`: `rationale, action_text, parent, stop, error`.
   - `outcome`: `kind, charged, call` (calls used after this decision), `node,
     parent, action` (structured edit / bundle / `{vector, label}`),
     `action_text, reason` (refusal / failure / revisit text), `solve_wall_s`.
   - `node`: the new design node (`id, parent, action, design, key, result,
     reading, call, source, decision, rationale, response, provenance`); null
     for refusals, revisits and stops.
   - `incumbent, remaining, wall_s`.
4. `footer`: `ledger` (`calls_used, budget_B, decisions, by_kind`), `stopped,
   stop_reason, failed, incumbent, incumbent_objective, score, wall_s, solver_s`.

`Result` = `objective, constraints[{name, op, value, limit, margin, units}],
feasible, diagnostics, failure, solver_seconds`; margin is signed and relative,
positive = satisfied.

## Replay and branching

`replay.verify` rebuilds each LLM prompt from the state before the decision and
compares its hash, re-feeds the logged reply / action / design through a fresh
`Episode`, re-solves every call live, and compares kind, charge, call index,
node id, parent, refusal text, design key, objective, constraint values,
feasibility, failure, ledger and score.

Replay also re-solves the supplied designs, checks the header problem against
the problems file, and replays archive answers against the archive named
(path + sha256) in the header.

`Episode.from_log(records, env, upto=t, branch=True, actor=...)` restores the
state after the first `t` decisions from logged results (no solver calls) and
returns an episode with a fresh id whose header carries `branch =
{from_episode, at_decision: t}` and the continuing actor; siblings continue
from the same visible prefix with distinct decision seeds.

## Score (spec §5)

q_j for the best feasible design held after j counted calls (supplied designs
held from call 0): 0 while none is feasible; 0.5 at feasibility; 0.5 + 0.5·f
with f the clipped fraction from the `ordinary` to the `better` witness.
S(P) = 0.7·mean(q_1..q_P) + 0.3·q_P at P = 20 and P = B; early stops carry q
forward. Aggregate: seeds → problems → families (equal weight). Also reported:
feasible rate, a per-problem table (physical objective at B, witnesses,
violations of the least-violating design when none is feasible, calls to first
feasibility), the family median of objective / ordinary witness, failed
episodes per method (counted, never silently dropped), ledger counts, wall and
solver time, and each method's parameters and tuning provenance.

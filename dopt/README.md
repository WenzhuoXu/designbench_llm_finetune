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

Orchard job: `slurm/dopt_toy_run.sh` (env: `/project/community/wxu2/dopt/envs/harness`).

## A family (`DesignEnv`, spec §3)

`load, grammar, apply, solve, render, key` as in the spec, plus three helpers:
`describe(design)` (native printout of a design), `legal_edits(design, rng)`
(finite list of single native edits; the gates draw from it) and
`vector_space / to_vector / from_vector` (the references' full vector).
Designs must be JSON-serialisable; the toy family stores the complete solver
input in the design so `solve` is a pure function of it. Families override
`apply_edit`; the base `apply` makes bundles all-or-nothing and reports every
element's state in the refusal. Register a family in `dopt/families/__init__.py`.

## Reply contract (spec §4)

```
<thinking, at most think_budget_tokens>
<rationale>
ACTION: VERB(args) | BUNDLE[VERB(...); VERB(...)] | STOP
PARENT: #id
```

## Call accounting

| outcome kind | charged | when |
|---|---|---|
| `solve` | 1 | design evaluated live |
| `divergence` | 1 | solver returned a failure (e.g. mechanism) |
| `archive` | 1 | exact match of key, solver name/version/settings and scenario in the archive; provenance in the node |
| `refused` | 1 | unknown parent, verb, arity, type or range; apply refusal; any refused bundle element |
| `unfinished` | 1 | thinking not closed, over the budget, cut at the token limit, or endpoint error |
| `malformed` | 1 | no `ACTION:`, no `PARENT:`, or no rationale |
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
   - `reply`: raw endpoint output — `raw, reasoning` (archived thinking),
     `answer, finish_reason, think_closed, think_tokens, think_tokens_method,
     usage, latency_s, seed, error`.
   - `parsed`: `rationale, action_text, parent, stop, error`.
   - `outcome`: `kind, charged, call` (calls used after this decision), `node,
     parent, action` (structured edit / bundle / `{vector, label}`),
     `action_text, reason` (refusal / failure / revisit text), `solve_wall_s`.
   - `node`: the new design node (`id, parent, action, design, key, result,
     reading, call, source, decision, rationale, response, provenance`); null
     for refusals, revisits and stops.
   - `incumbent, remaining, wall_s`.
4. `footer`: `ledger` (`calls_used, budget_B, decisions, by_kind`), `stopped,
   stop_reason, incumbent, incumbent_objective, score, wall_s, solver_s`.

`Result` = `objective, constraints[{name, op, value, limit, margin, units}],
feasible, diagnostics, failure, solver_seconds`; margin is signed and relative,
positive = satisfied.

## Replay and branching

`replay.verify` rebuilds each LLM prompt from the state before the decision and
compares its hash, re-feeds the logged reply / action / design through a fresh
`Episode`, re-solves every call live, and compares kind, charge, call index,
node id, parent, refusal text, design key, objective, constraint values,
feasibility, failure, ledger and score.

`Episode.from_log(records, env, upto=t, branch=True)` restores the state after
the first `t` decisions from logged results (no solver calls) and returns an
episode whose header carries `branch = {from_episode, at_decision: t}`; a new
actor continues from that visible prefix. Siblings from one prefix share it.

## Score (spec §5)

q_j for the best feasible design held after j counted calls (supplied designs
held from call 0): 0 while none is feasible; 0.5 at feasibility; 0.5 + 0.5·f
with f the clipped fraction from the `ordinary` to the `better` witness.
S(P) = 0.7·mean(q_1..q_P) + 0.3·q_P at P = 20 and P = B; early stops carry q
forward. Aggregate: seeds → problems → families (equal weight). Also reported:
feasible rate, physical objective, violations of the least-violating design
when none is feasible, calls to first feasibility.

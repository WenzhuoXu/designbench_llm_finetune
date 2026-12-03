# dopt harness runs (toy family, development only)

## toy_run2 — current code (exact apply, cold-start format v1)

**Setup:**
- 24 toy problems (12 repair starts, 12 headroom starts), B = 40, 3 seeds, 7 comparators: 504 episodes.
- Ran on trace `biosimmlab`, slurm 774365.
- Logs are at Google Drive `gdrive:dopt_backup/trace/scratch/dopt/runs/harness/toy_run2/episodes/` (md5-checked; cluster copy cleared 12-02; restore: `~/bin/rclone copy gdrive:dopt_backup/trace/scratch/dopt/runs/harness/toy_run2 DEST -l`).

**Replay:** 504 of 504 episodes replay-verified, with problems checked against `problems.jsonl`.

| method | S_20 | S_B | feasible @20 | feasible @B | wall s / episode |
|---|---|---|---|---|---|
| greedy | 0.270 | 0.288 | 0.556 | 0.611 | 0.04 |
| turbo (SCBO, reference) | 0.256 | 0.279 | 0.528 | 0.625 | 154.4 |
| evo (μ+λ) | 0.252 | 0.264 | 0.514 | 0.556 | 0.06 |
| cmaes (reference) | 0.254 | 0.259 | 0.514 | 0.528 | 0.44 |
| phi_select | 0.250 | 0.253 | 0.500 | 0.514 | 0.04 |
| nsga2 (reference) | 0.250 | 0.250 | 0.500 | 0.500 | 0.10 |
| uniform | 0.250 | 0.250 | 0.500 | 0.500 | 0.05 |

Gains come only from repairing infeasible starts. Within 40 calls, the comparators do not reach the band between the ordinary and better witnesses. `toy_run1/` holds the same run made under the earlier apply, which clamped and rounded.

## teacher_check — teacher endpoint end to end (3 calls, $0.0225)

**Setup:**
- Teacher: DeepSeek-V4.1-Flash-1017 via OpenRouter, pinned to `deepinfra/fp8`, effort high.
- Problem: toy problem 0, generated with split `train` for this check only.

**Calls:**

| call | thinking (Qwen tokens) | accepted | outcome |
|---|---|---|---|
| 1 | 2,603 | yes | row built |
| 2 | 20,939, then 39,014 on the redraw (cut at max_tokens) | no | first draw executed, no row |
| 3 | 9,953, then 12,198 | no | first draw executed, no row |

**Checks:**
- Replay: verified.
- Row: 6,760-token prompt ending in `<|im_start|>assistant\n<think>\n`, 2,728-token completion, mask all 1.
- Chat template: the tokenizer at snapshot `1d4bf0f2` has the same sha as the dx38 training template.

**Behaviour and endpoint:**
- At effort high, 2 of 3 decisions overran the 8k budget.
- The teacher raised the truss depth to the bound, sized by hand to FOS 1.5, then tried titanium tension members.
- That reached the better witness within 2 calls (S_B 0.989 with carry-forward).
- The first-party `deepseek` endpoint is excluded by the OpenRouter account's data policy, so the provider is `deepinfra/fp8`.

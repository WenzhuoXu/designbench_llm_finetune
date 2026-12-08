# hzn1: horizon of sibling-value differences at cs3 (prepared 12-08, not launched)

Coordinator order 12-08 ~12:00 (owner's question: "8次到底有没有好坏？到底几次有信号？"). Rollout-only from cs3
(merged_run3, no adapter), training sampling settings. Prepared only: the stage sits in `dopt_sft/pending`, not
in `stages`.

## Files

| file | where | role |
|---|---|---|
| `hzn_draw.py` | `$R9/hzn1/` | 100 starts drawn exactly as r3h draws from `pool_r3h_9b` (impl_r3h `DoptPrefixDataset`, seed 0, k_calls 10, fix/lrn/per-stratum 8/8/1, items 0..99) |
| `starts_hzn1.jsonl` | `$R9/hzn1/` | the draw, sha1 `ed0ea13d32f8336f5a84d29fa0cfb0e2d4757a22` |
| `hzn_collect.py` | `$R9/hzn1/` | new scheduler: phase A (4 siblings x 1 counted call, cap 2 decisions) then phase B (3 continuations x 9 counted calls, cap 18 decisions) per sibling; md5 `5ebc6ba21b0c397e205800c1f9e71f0f` |
| `hzn_readout.py` | `$R9/hzn1/` | v_k for k = 1..10, ICC, D_k (and 40 D_k), zero share, within-group slope; se clustered by start; md5 `1f98be996e5a8067e68a3d3b43f6008b` |
| `hzn_estimate.py` | `$R9/hzn1/` | decision count and wall time from the gen_profile latency model |
| `58_hzn1_9b.sh` | `dopt_sft/pending/` | chain stage (4 TP1 vLLM servers, 8 client shards, readout, Drive copy); sha1 `b2a93137956ef1a5d6cb3c671f38f9c9faf0d645` |

`R9=/project/community/wxu2/dopt_b1_9b`. Everything else is existing code: harness 55159df (`LLMActor`,
`Episode.from_log(branch=True)`, `fit_messages`/`context_record`, `decision_seed`, `dopt.score.trajectory`), the
trainpool server block, kwin's reward terms.

## Draw

100 starts on 95 problems, 25 per family; source base 82, initial 18. T1 improve 13 / repair 12; T2-T4 improve 17 /
repair 8 each. 82 starts have >= 11 calls left; 18 have 2-9 (T1 3,5,6,6,7,9; T2 4,7,8,9; T3 2,5,7,7; T4 4,5,7,9).

## Size and time (four H100s, 200 sessions in flight)

- decisions: 400 (A) + 9,960 counted calls x 1.05 = 10,458 (B) = 10,858 in all. The order's 11.7k assumes every
  continuation gets 9 calls; 216 of the 1,200 continuations (the 18 short-budget starts) end earlier.
- model generation 94.8 min; with the 2-11% under-estimate seen on run2: 97-105 min. Add ~5 min server start and
  solver checks, and the readout.

## Things that bend the readout

1. Budget truncation: the 18 short-budget starts give v_k that stop growing before k = 10. The zeros are real S_B
   terms, but they mix horizons; `groups_full_window` per k is reported.
2. T4 scale: v4 `train.jsonl` and `train_r3add.jsonl` carry no q_scale; the readout applies 'log' (rev 2, binding
   rule 6). kwin's train extraction used linear T4, so T4 numbers are not comparable to kwin's.
3. Ties in D_k: many v_k are 0 at small k; tied siblings share the pick (mean of the tied set).
4. ICC at k >= 2 still contains the shared call-1 difference; `icc_2k` on v_k - v_1 is reported beside it.
5. Phase A cap of 2 decisions: a sibling that makes no counted call is counted and its group left out.
6. Continuations ended by the 18-decision cap or by prompt overflow are not true zeros; counts by end reason are
   reported.
7. The latency model was fitted on veRL rollouts, not on the OpenAI-server path used here.

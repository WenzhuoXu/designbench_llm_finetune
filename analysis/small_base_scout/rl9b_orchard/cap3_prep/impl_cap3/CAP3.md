# impl_cap3 = impl_cap2 + capability stage 3 (coordinator 12-09 08:20)

Recipe: `analysis/b27_eval_20261207/PLAN_capstage_20261208.md`, section "Stage 3 (cap3) as fixed 12-09 08:15"
(roundtable 20261209-074459-bbdd). Stage script: `dopt_sft/stages/62_cap3_9b.sh`; run dir `dopt_b1_9b/cap3`, seeded
from cap2's `global_step_44` (global steps 45-68). Files not listed here are byte-identical to impl_cap2.

| file | change |
|---|---|
| `dopt_rl/reward.py` | `UTILITY = {"T4\|improve": "log"}`, `LOG_OFFSET = .01`, `log_gain`; `call_reward(..., cell)` pays T4 improve as ln[(C_before + .01) / (C_after + .01)] (x C_O, floored at 0 like the linear gain); every other cell keeps the linear incumbent gain / s_P |
| `dopt_rl/harness_worker.py` | the session keeps its cell (`<family_id>\|<phase>` of the pool entry) and passes it to `call_reward`; phase0 "anchor" = a feasible-incumbent start (only phase0 "repair" ends at the first feasible design) |
| `dopt_rl/pool.py` | phase "anchor"; draw keys with a class (`T4\|improve#sheets` / `#bare`: design0 with spreader sheets / without, read from the problem header of the fixed entries' logs); per key half fixed / half learner, then the other source, then the other class of the cell, then cap2's same-cell fallback; `T3\|anchor` drawn from the bank `dopt_anchor_bank` by band = (update - 44) // 8 (b0 rho .10-.25, b1 .25-.50, b2 .50-1.0 with the last 8 of the cell's 40 slots on native design0 starts), problems rotate before a start is reused, an empty band falls to the nearest filled band, an empty bank to T4 improve; bank entries live apart from the pool (no UCB, no retirement, no compaction); learner ends of anchor sessions are never admitted; stats `draws_key/*`, `anchor_draws/*`, `anchor_band`; state adds the anchor draw counters |
| `configs/b1_9b.yaml` | `dopt_cell_counts` T4\|improve#sheets 28, #bare 28, T3\|anchor 40, T2\|improve 16, T1\|repair 6, T3\|repair 4, T4\|repair 4, T2\|repair 2; `dopt_cell_fix_lrn` halves, T3\|anchor [40, 0]; `dopt_cell_min_remaining` T2\|improve 5, T4\|improve 5; `dopt_anchor_bank` / `_start` 44 / `_band_len` 8 / `_native_slots` 8; `gamma_cells` 1.0 for T2\|improve, T4\|improve, T3\|anchor; `adv_reseed_cells` [T4\|improve, T3\|anchor]; `total_training_steps` 68 |
| `configs/agent_loops_9b.yaml` | `cell_windows` and `call_weight_cells` add T3\|anchor and T4\|improve ([5, 10]; weight .3 + .7 (41 - c) / 40) |
| `scripts/build_cap3_seed.sh` | replaces build_cap2_seed.sh: seed from cap2's global_step_44 (refused unless cap2/DONE and latest = 44); adv_scale.json with T4\|improve out of `reseeded` and `reseed_buf` (its cap2 record kept under `cap2_T4_improve`) |

Bank: `dopt_b1_9b/cap3_prep/bank/anchor_bank.jsonl` from `cap3_prep/cap3_anchor.py` (CPU anchor search) and
`cap3_prep/build_anchor_bank.py` (fresh episodes: design0 := reset, reading0 := its solve, prior_evals [], native s_P;
entries by the pool build's own `_add_prefixes`, k = 5).

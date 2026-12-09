impl_cap2 (coordinator 12-08 21:35, capability stage 2, PLAN_capstage_20261208.md "Stage 2 (cap2) as fixed 12-08 21:35")
= impl_cap1 with these files changed; every other file is byte-identical to impl_cap1 (= impl_r2):
  dopt_rl/adv.py            impl_r3h's (estimator h: branch_only, up_cap None, 12-row ranges) + gamma_cells (per-cell
                            discount) + stats ret_vals + AdvScale.reseed (carried S of a cell replaced once by its own
                            j = 0 range, pooled over updates until 12 values)
  dopt_rl/trainer.py        impl_r3h's (adv_version h) + dopt.gamma_cells (h accepts gamma .95 with it) + dopt.adv_reseed_cells
                            + metrics dopt/adv_ref, dopt/adv_reseeded/<cell>, dopt/adv_reseed_pending
  dopt_rl/agent_loop.py     cell_windows (per-cell k_calls / k_dec_max), call_weight_cells; rows carry r_raw, c_abs, k_calls
  dopt_rl/harness_worker.py open takes call_weight; step multiplies the per-call reward by .3 + .7 (41 - ep.calls) / 40
                            (absolute post-call index) and returns r, r_raw, c_abs; repair stop at first feasibility kept
  dopt_rl/pool.py           cell keys dopt_cell_counts / dopt_cell_fix_lrn / dopt_cell_min_remaining: cell schedule,
                            remaining-calls eligibility in _usable (every draw path) and in the 20-entry fixed minimum,
                            same-cell fallback (timed retirements of the cell before leaving it), _admit by destination
                            cell (drawn + remaining), uniform over eligible sibling ends; stats draws_src/<cell>|F|L, cross_cell
  configs/b1_9b.yaml        cell keys replace cap1's family keys; adv_version h, gamma_cells, adv_reseed_cells,
                            ppo_mini_batch_size 128, total_training_steps 44 (header lists every change)
  configs/agent_loops_9b.yaml  cell_windows {T2|improve: [5, 10]}, call_weight_cells [T2|improve]
  scripts/ckpt_backup_loop.sh  one more backup round after the trainer ends (the last checkpoint reaches Drive)
  scripts/build_cap2_seed.sh   NEW: cap2 run dir from cap1's global_step_20 (called by stages/61_cap2_9b.sh)
Local sources: analysis/small_base_scout/rl9b_orchard/cap2_prep/ (impl_cap2/, 61_cap2_9b.sh, range_j0.py, CAP2_PREP.md).

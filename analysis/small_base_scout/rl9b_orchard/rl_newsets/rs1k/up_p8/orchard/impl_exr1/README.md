# impl_exr1 (path stage 8, coordinator 12-19 05:45)

Orchard: `dopt_b1_9b/impl_exr1` = `impl_txr1e` with the files below replaced or added (this folder holds only those).
Spec: `analysis/training_path_20261215/STAGE8_GEMINI.md` sections 2, 3, 5 with the coordinator's amendments 1-6.

| file | change |
|---|---|
| `dopt_rl/t2val.py` | NEW: fin_t2cd, deterministic cyclic coordinate descent over the 7 CST weights by the env's own steps (u0: SET_LE_RADIUS x1.25 / x0.8; u1-u3, l1-l3: MOVE_CP +-0.004), + then -, first strict feasible CD drop, cap 40 calls, own cache `DOPT_T2CD_CACHE` |
| `dopt_rl/t1tree.py` | tree returns for T3 (class finish, t3val) and T2pub (fin_t2cd); utility -F/s_P with s_P from `s_table_exr1.json`; repair arrival weight on the f part of the q join (T3 / T2pub); archive records as lists (T3 class cells; T2pub best / early / latest-post slots) |
| `dopt_rl/pkval.py` | `end_class` T2pub branch: post = raw-infeasible end with more than one of the 7 free weights changed |
| `dopt_rl/pool.py` | experience buffer E_c per tree cell; replay draws in the first ceil(lrn/2) learner slots; list archive records; `replay_update` |
| `dopt_rl/agent_loop.py` | rows carry `dopt.rep` (the E_c record of a replay draw) |
| `dopt_rl/trainer.py` | `dopt.exr1`: injection of tau* as trunk b = 4 / leaf l = 0, ratchet, admission, K_T2pub at update 1, replay rows out of observe / progress, ref sentinel |
| `dopt_rl/losses.py` | `dopt_gpg_luffy` (LUFFY -pi/(pi+0.1) A on replayed tokens, gpg elsewhere) and KL wrapper (0 on replayed tokens) |
| `configs/b1_9b_exr1.yaml` | exr1 true, T2pub family, T3 / T2pub trees, mini-batch 288, loss dopt_gpg_luffy, env DOPT_T2CD_CACHE / DOPT_EXR1_STABLE / q_table_exr1 |
| `scripts/tables_exr1.py`, `t2cd_prewarm.py`, `quotas_exr1.py` | NEW: q / s tables, fin_t2cd pre-warm with timing, draw quotas by variant + shifts |

`configs/q_table_exr1.json` and `s_table_exr1.json` are data built on Orchard (`exr1_prep/node_steps_exr1.sh tables`,
`fill_stable_exr1.py`), not copied here.

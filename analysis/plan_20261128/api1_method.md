# api1: budgeted design through the simulator API, trained by on-policy turn GRPO (decided 2026-11-28)

Owner, 11-28:
- the simulator is the physics standard and the model calls it as an API, instead of rebuilding the physics itself;
- no strict reasoning checks, everything is conditional on reaching the goal;
- on-policy RL on the model's own reasoning is allowed, but it must be useful.

This spec is round-6 plan A (`round6/plan_A.md`) cut to the method. Every apparatus that existed only to answer reasoning-check rulings is removed. The parts that make the training useful are kept.

## Task (harness v3ra, from v3rc `--checks`)
- **What the model sees and does.** It sees the design state as now, plus one interface paragraph:
  - any legal move may be simulated on a copy with `<call>VERB(args)</call>`; the design does not change;
  - it commits a move with `<action>VERB(args)</action>`;
  - every call costs 1, refused calls included; an uncalled commit costs 1; committing a move already called at this design is free;
  - the prompt shows `CALLS LEFT: b of B`.
- **API LOG.** The episode's own calls and commits, one line each, taken from the simulator's output.
- **Caps.**
  - Up to 4 calls per design, 40 replies per episode.
  - Budget B = 20 at evaluation; B in {8, 16, 24} in training.
  - Thinking is capped at 3,000 tokens with a forced close; the same cap applies to every arm.
- **Verbs.** Native verbs only.
- **Families.** The 3 native families are ready now: engibench, grid2op, photonics. `check_text` is to be added for circuit2, frame3d2, grid2, seir2 and traffic2, through each domain's own `describe()`. thermal2, inventory2 and molopt stay out of training and are read as transfer.

## Training
- **Starting point.** Untrained Qwen3.8-27B with a fresh LoRA (r 64, alpha 128, dx38 target modules). No dx38, pref1 or chk1 weights.
- **States.** Base + API episodes on training-pool problems, never on benchmark problems. At most 4 states per problem, balanced by family. Refreshed from the policy's own episodes at steps 20 and 40. 15 problems per family are kept back as dev.
- **Reward.** One turn is up to 4 calls followed by a commit; its reward is r = V − 0.1·k.
  - V is the outcome of the commit:
    - refused: −0.5;
    - feasible: +1;
    - applied but infeasible: 0.25·clip(ΔΦ/σ_s, −2, 2), where Φ is `dataxp/potential.py` and σ_s is the spread of ΔΦ over the state's legal set.
  - k is the number of charged evaluations in the turn.
- **Algorithm.**
  - Advantage = r − group mean, with no std division.
  - PPO clip .2, KL .001 to the base, lr 1e-5.
  - Sampling at T 1.0.
  - Loss on think text and tags, with tool results masked.
- **Batch and length.** 16 states × 8 samples per step, 60 steps.
- **grid2op.** Prompts over 18k tokens are dropped from training only.

## Usefulness checks (method checks, not benchmarking)
1. **S0a.** Base + API on the 176 native benchmark problems, 1 run. This gives:
   - the reference curve, feasible within N = 5, 10, 20 calls, with `calls_curve.py`, cached commits free;
   - the call rate by choice;
   - the starting state pool.
   If the base calls in under 3% of turns, 25% of training turns carry "this turn, call at least one move before committing". The evaluation prompt never does.
2. **S0b.** Gradient agreement of the turn advantage at base weights, with `grad_probe.py`, 384 states × 8 samples, same-family and cross-family. If the cross-family value is near the earlier records (< .002), batch each step within a family before spending 60 h.
3. **In-run.** The dev curve every 10 steps on the 120 dev problems. Stop at step 20 if it has not risen by 2 se.
4. **Final read.**
   - The held-out benchmark problems of the training families: tuned vs base + API in the same harness, 2 runs each, at N = 5, 10, 20.
   - The never-trained families as the transfer read.
   - Random and phi_select from the existing records as reference.
   - Black-box optimiser comparators are built only after the skill works.

## Decided technical points (mine, 11-28)
- Answer and tag tokens carry the RL loss like the think tokens; nothing is masked except tool output.
- grid2op move-independent metrics need no special handling: the reward is feasibility and potential, not per-line direction.
- No EXPECT line and no reasoning-check reward term.

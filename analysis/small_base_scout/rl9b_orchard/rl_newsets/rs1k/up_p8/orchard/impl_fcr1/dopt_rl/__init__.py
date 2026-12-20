"""dopt_rl: B1 learner RL on dopt continuations (analysis/dopt_b1/design_v2.md), veRL 4f8f090a.

Scope: method and data only.

Modules
  reward.py      per-call reward from harness state (design_v2 section 4)
  adv.py         GiGPO advantage with the replayed prefix as the only anchor (section 5); registry entry
  pairs.py       P7 fallback: pair rule and pair-loss coefficients (section 9.2-9.5), pure functions
  agent_loop.py  veRL AgentLoop: generation, rows, and the client of the harness workers (section 3)
  harness_worker.py  the harness side of a session (restore, render, solve, reward, log) under the
                 solver bundle's python, the stack measurement renders and solves with
  pool.py        prefix pool builder (trace, CPU) and the prefix dataset / sampler (sections 1-2)
  ref_adapter.py (unused since v3: B1 starts from the base, so the stock adapter-off pass is the reference)
  trainer.py     V1 sync trainer subclass (GPG mode and pair mode), TaskRunner, hydra entry point

The harness (package `dopt`, format v2) must be importable next to this package.
"""

__version__ = "b1-impl-4 (2026-12-03, start from base)"

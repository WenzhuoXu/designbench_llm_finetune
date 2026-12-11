"""Hand-off set and per-reply payment of stage 66 cap5fv: ONE module, called by the trainer's plan (dopt_vm/prover.py serve_dir,
bundle python), by the trainer's payment (dopt_rl/trainer.py _g_delta, verl python) and by the stage-67 scorer.
PHASE 2 (coordinator 12-11): the definitions are held; phase 1 fixes only the interface the infrastructure calls.
Both calls are per group (the siblings of one start: same problem, same start state), so a group-relative term (the repair
bonus) and a start design shared by the siblings sit in the same function as the per-session hand-off set.

No dopt import at module level (the verl python imports this module); harness objects are passed in.

  plan_group(sessions, env, family) -> {base: plan}
        bundle python, no solver call. sessions = {log base name: the session log's records (header, supplied, decisions,
        footer)}; env = the family's env loaded with the group's problem. Each plan is a JSON-serialisable dict with at least
        "designs": [{"key": design key, "design": design dict, "role": "start" | "step"}, ...] in the order they should be
        finished ("start": hand-off designs of the shared start state); everything else the payment needs is the plan's own
        content. prover.py writes each plan to <sdir>/plans/<base>.json with "units" {design key: fin#<family>#<sha>} added,
        or {"error": ...} when plan_group raises (every session of the group is then unvalued).
  pay_group(plans, fin, rows, cfg) -> {base: [delta per row] | None}
        verl python. plans = {base: plan}; fin = {design key: finisher result (finisher.finish_bounded fields) or None when
        the unit has no complete result}; rows = {base: the session's rows in decision order (dicts with j, c_abs, r_raw, u,
        phase0, family_id)}; cfg = the trainer's finisher settings (S_fit per cell, raw weight, repair beta, ...). Returns the
        per-row delta in S_fit units of the session's head, or None for an unvalued session.
"""

from __future__ import annotations

PHASE = 1


def plan_group(sessions, env, family):
    raise NotImplementedError("dopt_vm.handoff.plan_group: hand-off set (phase 2)")


def pay_group(plans, fin, rows, cfg):
    raise NotImplementedError("dopt_vm.handoff.pay_group: per-reply payment (phase 2)")

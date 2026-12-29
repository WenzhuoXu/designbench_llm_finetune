#!/bin/bash
# think_check.sh TAG: the launcher's think stop as a subprocess, on progress.jsonl as the trainer's own code wrote it (walk.sh).
# RUN walk_a (12% at the budget: no stop) and RUN TAG (every reply at the budget: stop), with the stage's exports.
W=/project/community/wxu2; R9=$W/dopt_b1_9b; G=$R9/rev29_prep/diag2; IMPL=$R9/impl_diag2
WALK_BUDGET=1 bash $G/prep/walk.sh $IMPL $1 8
tail -3 $G/walk_$1/walk.log | cut -c1-200
for t in a $1; do
  echo "== walk_$t"
  python3 -c "import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l); print(r['step'], r['mode'], r['think_budget'], r['think_budget_n'])" $G/walk_$t/progress.jsonl
  env DIAG2_THINK_CHECK=1 DOPT_B1_9B_MODEL=$R9/merged_fcr1g17 DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$G/walk_$t DOPT_B1_9B_POOL=$R9/pool_pkb1 DOPT_B1_9B_HARNESS=$R9/harness_rs1le \
    DOPT_B1_9B_FAMILIES="T1pub T3 T4 T2pub" DOPT_B1_9B_CONFIG_NAME=b1_9b_diag2_t4_unpin DOPT_B1_9B_T1PUB_STACK=$R9/lab27/t1we/stack \
    bash $IMPL/scripts/diag2_stage_9b.sh; echo "launcher rc $?"
done

#!/bin/bash
# lab27 step 2 target table (recipe section 4): readout D at three seeds (cs3_seeds/readout_seed3.py, as run_seed3_orch_cap4v.sh)
# of the step-2 arm against cs3's stored three-seed episodes (meas_cs3_s12: seed 0 = meas_r3 copies, seeds 1-2), both arms
# scored on the REBUILT references (stdeval REFERENCES_T3T4_20261211.md):
#   T3  refs/T3_heldout_ref20261211b.jsonl        (trace v4.1/T3/heldout_ref20261211b.jsonl, md5 fe092441...)
#   T4  refs/T4_heldout_rev2_ref20261211.jsonl    (trace v4.1/T4/heldout_rev2_ref20261211.jsonl, due about 06:30 12-12)
# The target is part (b) of the readout-D split (after both arms are feasible, plus the .3 final term) in the T3 and T4 cells.
# Without the T4 file the table is T3 only (rerun this script when the file is in refs/). CPU only; stored episodes.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; S2=$R9/lab27/step2; W=$R9/rl9beval_orch/drc; E=$W/rl9beval; S=$E/seed3
C=$E/meas_cs3_s12/runs/sft; T=${S2_WORK:-$S2/work}; MS=$T/meas
P3=$S2/refs/T3_heldout_ref20261211b.jsonl; P4=$S2/refs/T4_heldout_rev2_ref20261211.jsonl
source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
export DOPT_CODE=$W/repo_meas PYTHONPATH=$W/repo_meas:$S PYTHONDONTWRITEBYTECODE=1
[ -f $MS/EVAL_DONE ] || { echo "measurement not finished ($MS/EVAL_DONE missing)"; exit 3; }
[ "$(md5sum < $P3 | cut -d' ' -f1)" = fe092441f3249b97342273c7d9927d9f ] || { echo "T3 rebuilt reference file missing or changed"; exit 4; }
EP=()
for k in 0 1 2; do
  EP+=(--ep "cs3:$k=$C/episodes_T*/cs3_qwen35_9b/*__s$k.jsonl")
  EP+=(--ep "lab27s2:$k=$MS/runs/sft/episodes_T*/lab27s2_qwen35_9b/*__s$k.jsonl")
done
if [ -s $P4 ]; then
  PR=(--problems $P3 --problems $P4 --drop T4_board_0044); OUT=$MS/seed3_vs_cs3_rebuilt_T3T4
  echo "problem files: T3 $(sha256sum < $P3 | cut -c1-16), T4 $(sha256sum < $P4 | cut -c1-16)"
else
  PR=(--problems $P3); OUT=$MS/seed3_vs_cs3_rebuilt_T3
  echo "T4 rebuilt reference file $P4 not present: T3 table only"
fi
$DOPT_PY $S/readout_seed3.py --ref cs3 "${EP[@]}" "${PR[@]}" --out $OUT && echo "TABLE $OUT.md"

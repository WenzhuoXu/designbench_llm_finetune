#!/bin/bash
# lab27 step 2 target table (coordinator 12-12, amended; recipe section 4): readout D at three seeds (cs3_seeds/
# readout_seed3.py, as run_seed3_orch_cap4v.sh) of the step-2 arm against cs3's stored three-seed episodes (meas_cs3_s12:
# seed 0 = meas_r3 copies, seeds 1-2) on held-out T4 only. Target: part (b) of the readout-D split (after both arms are
# feasible, plus the .3 final term) in the T4 cell. T3 is not measured in this step.
# References: the rebuilt T4 file when it exists (stdeval REFERENCES_T3T4_20261211.md; trace v4.1/T4/
# heldout_rev2_ref20261211.jsonl, copied to step2/refs/), else the current held-out file of cs3's readout
# (meas/data/v4.1/T4/heldout_rev2.jsonl, run_seed3_orch_cap4v.sh:16); T4_board_0044 dropped as in that readout.
# Rerun this script when the rebuilt file arrives. CPU only; stored episodes.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; S2=$R9/lab27/step2; W=$R9/rl9beval_orch/drc; E=$W/rl9beval; S=$E/seed3
C=$E/meas_cs3_s12/runs/sft; T=${S2_WORK:-$S2/work}; MS=$T/meas
P4R=$S2/refs/T4_heldout_rev2_ref20261211.jsonl; P4O=$W/meas/data/v4.1/T4/heldout_rev2.jsonl
source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
export DOPT_CODE=$W/repo_meas PYTHONPATH=$W/repo_meas:$S PYTHONDONTWRITEBYTECODE=1
[ -f $MS/EVAL_DONE ] || { echo "measurement not finished ($MS/EVAL_DONE missing)"; exit 3; }
EP=()
for k in 0 1 2; do
  EP+=(--ep "cs3:$k=$C/episodes_T4/cs3_qwen35_9b/*__s$k.jsonl")
  EP+=(--ep "lab27s2:$k=$MS/runs/sft/episodes_T4/lab27s2_qwen35_9b/*__s$k.jsonl")
done
if [ -s $P4R ]; then
  P4=$P4R; OUT=$MS/seed3_vs_cs3_T4_rebuilt
else
  P4=$P4O; OUT=$MS/seed3_vs_cs3_T4_current
  echo "rebuilt T4 reference file $P4R not present: table on the current held-out T4 file"
fi
echo "T4 problem file $P4 (sha256 $(sha256sum < $P4 | cut -c1-16))"
$DOPT_PY $S/readout_seed3.py --ref cs3 "${EP[@]}" --problems $P4 --drop T4_board_0044 --out $OUT && echo "TABLE $OUT.md"

#!/bin/bash
# cap5fv2 (stage 69, DRAFT 12-11, coordinator phase 2 item 8): three-seed tables of the stage-68 final adapter, from
# run_seed3_orch_cap4v.sh with the arms set by the start pair instead of the cap1-cap4v line:
#   (i)  ref cs3 seeds 0-2; arms: the start (BASE_EP, method BASE_METH) and cap5fv2 (MS)  -> $MS/seed3_vs_cs3.{md,json}
#   (ii) ref = the start; arm cap5fv2                                                     -> $MS/seed3_vs_start.{md,json}
# CPU only, stored episodes; run_seed3.sh's problem files, drop and readout (readout_seed3.py). The T4 cap5fv2 episodes carry the
# hand-off sentence (PLAN method 6), the start's do not: the T4 S_B lines compare the two prompts as run.
set -uo pipefail
W=/project/community/wxu2/dopt_b1_9b/rl9beval_orch/drc; E=$W/rl9beval; S=$E/seed3; C=$E/meas_cs3_s12/runs/sft
N5=${N5:?N5 (cap5fv2 step) unset}; MS=${MS:-$E/meas_rl9b_cap5fv2_$N5}
BASE_EP=${BASE_EP:?BASE_EP unset}; BASE_METH=${BASE_METH:?BASE_METH unset}
source /project/community/wxu2/dopt/solvers/env.sh; source /project/community/wxu2/dopt/solvers/env_pinned.sh
export DOPT_CODE=$W/repo_meas PYTHONPATH=$W/repo_meas:$S
P1=$W/meas/data/v4.1/T1/heldout.jsonl; P2=/project/community/wxu2/dopt/data/families/v4/T2/heldout.jsonl
P3=$W/meas/data/v4.1/T3/heldout.jsonl; P4=$W/meas/data/v4.1/T4/heldout_rev2.jsonl
echo "problem files (sha256/16): $(for f in $P1 $P2 $P3 $P4; do sha256sum < $f | cut -c1-16; done | tr '\n' ' ')"
[ -f $MS/EVAL_DONE ] || { echo "cap5fv2: $MS/EVAL_DONE missing"; exit 3; }
PR=(--problems $P1 --problems $P2 --problems $P3 --problems $P4 --drop T4_board_0044)
arm() { local a=$1 d=$2 m=$3 k; for k in 0 1 2; do EP+=(--ep "$a:$k=$d/episodes_T*/$m/*__s$k.jsonl"); done; }
EP=(); for k in 0 1 2; do EP+=(--ep "cs3:$k=$C/episodes_T*/cs3_qwen35_9b/*__s$k.jsonl"); done
arm start $BASE_EP $BASE_METH; arm cap5fv2 $MS/runs/sft b1cap5fv2_qwen35_9b_g$N5
$DOPT_PY $S/readout_seed3.py --ref cs3 "${EP[@]}" "${PR[@]}" --out $MS/seed3_vs_cs3
echo "(i) vs cs3 rc=$?"
EP=(); arm start $BASE_EP $BASE_METH; arm cap5fv2 $MS/runs/sft b1cap5fv2_qwen35_9b_g$N5
$DOPT_PY $S/readout_seed3.py --ref start "${EP[@]}" "${PR[@]}" --out $MS/seed3_vs_start
echo "(ii) vs start rc=$?"

#!/bin/bash
# cap4v (stage 65, 12-09): run_seed3_orch_cap3.sh plus STAGE cap4v (N4 = cap4v step, N3C = cap3 final step; ref cs3 over
# cap1, cap2, cap3, cap4v; paired cap4v vs cap3).
# Three-seed tables of a capability stage (cap2: coordinator 12-08 21:35, paired with cap1 and cs3; cap3: 12-09 08:20, the
# same paired table against cs3 as cap1's). CPU only, stored episodes; run_seed3.sh's problem files, drop and readout
# (readout_seed3.py: per-cell S_B, d vs the reference's seeds, seed-by-seed d, readout-D split (a)/(b), bounds, timing).
#   (i)  ref cs3 seeds 0-2; arms: every finished stage up to $STAGE (cap1 seeds 0-2 = meas_rl9b_cap20_s3, cap2 = meas_rl9b_cap44,
#        cap3 = meas_rl9b_cap68)                                              -> <stage meas>/seed3_vs_cs3.{md,json}
#   (ii) ref = the previous stage (cap2: cap1; cap3: cap2); arm $STAGE        -> <stage meas>/seed3_vs_<prev>.{md,json}
set -uo pipefail
W=/project/community/wxu2/dopt_b1_9b/rl9beval_orch/drc; E=$W/rl9beval; S=$E/seed3; C=$E/meas_cs3_s12/runs/sft
STAGE=${STAGE:?STAGE (cap2 | cap3 | cap4v) unset}
source /project/community/wxu2/dopt/solvers/env.sh; source /project/community/wxu2/dopt/solvers/env_pinned.sh
export DOPT_CODE=$W/repo_meas PYTHONPATH=$W/repo_meas:$S
P1=$W/meas/data/v4.1/T1/heldout.jsonl; P2=/project/community/wxu2/dopt/data/families/v4/T2/heldout.jsonl
P3=$W/meas/data/v4.1/T3/heldout.jsonl; P4=$W/meas/data/v4.1/T4/heldout_rev2.jsonl
echo "problem files (sha256/16): $(for f in $P1 $P2 $P3 $P4; do sha256sum < $f | cut -c1-16; done | tr '\n' ' ')"
declare -A MD METH
MD[cap1]=$E/meas_rl9b_cap20_s3; METH[cap1]=b1cap1_qwen35_9b_g20
MD[cap2]=$E/meas_rl9b_cap44;    METH[cap2]=b1cap2_qwen35_9b_g44
N3=${N3C:-${N3:-68}}; MD[cap3]=$E/meas_rl9b_cap$N3;    METH[cap3]=b1cap3_qwen35_9b_g$N3
MD[cap4v]=$E/meas_rl9b_cap${N4:-0};    METH[cap4v]=b1cap4v_qwen35_9b_g${N4:-0}
case $STAGE in cap2) PREV=cap1; UPTO="cap1 cap2" ;; cap3) PREV=cap2; UPTO="cap1 cap2 cap3" ;; cap4v) PREV=cap3; UPTO="cap1 cap2 cap3 cap4v" ;; *) echo "unknown $STAGE"; exit 2 ;; esac
OUTD=${MD[$STAGE]}
eps() { local a=$1 k; for k in 0 1 2; do EP+=(--ep "$a:$k=${MD[$a]}/runs/sft/episodes_T*/${METH[$a]}/*__s$k.jsonl"); done; }
PR=(--problems $P1 --problems $P2 --problems $P3 --problems $P4 --drop T4_board_0044)
EP=(); for k in 0 1 2; do EP+=(--ep "cs3:$k=$C/episodes_T*/cs3_qwen35_9b/*__s$k.jsonl"); done
for a in $UPTO; do
  if [ -f ${MD[$a]}/EVAL_DONE ]; then eps $a; else echo "(i) $a left out: ${MD[$a]}/EVAL_DONE missing"; fi
done
$DOPT_PY $S/readout_seed3.py --ref cs3 "${EP[@]}" "${PR[@]}" --out $OUTD/seed3_vs_cs3
echo "(i) vs cs3 rc=$?"
if [ -f ${MD[$PREV]}/EVAL_DONE ]; then
  EP=(); eps $PREV; eps $STAGE
  $DOPT_PY $S/readout_seed3.py --ref $PREV "${EP[@]}" "${PR[@]}" --out $OUTD/seed3_vs_$PREV
  echo "(ii) vs $PREV rc=$?"
else
  echo "(ii) not run: ${MD[$PREV]}/EVAL_DONE missing"
fi

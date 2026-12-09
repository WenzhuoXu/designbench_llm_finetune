#!/bin/bash
# Three-seed restatement against the cs3 reference (coordinator 12-09 01:45). CPU only, stored episodes only.
#   no ARM:              order 2: g40 and rk32 (seed 0 each) against cs3 seeds 0-2 (meas_cs3_s12).
#   ARM, MD, METHOD set: order 1: that stage's seeds 0-2 (MD/runs/sft/episodes_T*/METHOD) against cs3 seeds 0-2.
# T4_board_0044 is shown separately and left out of the 'w/o' cells.
set -uo pipefail
W=/home/wxu/dopt_9b; E=$W/rl9beval; S=$E/seed3; C=$E/meas_cs3_s12/runs/sft
export DOPT_CODE=$W/repo_meas
source /storage/wxu/dopt/solvers/env.sh; source /storage/wxu/dopt/solvers/env_pinned.sh
export DOPT_CODE=$W/repo_meas PYTHONPATH=$W/repo_meas:$S
P1=$W/meas/data/v4.1/T1/heldout.jsonl; P2=/storage/wxu/dopt/data/families/v4/T2/heldout.jsonl
P3=$W/meas/data/v4.1/T3/heldout.jsonl; P4=$W/meas/data/v4.1/T4/heldout_rev2.jsonl
echo "problem files (sha256/16): $(for f in $P1 $P2 $P3 $P4; do sha256sum < $f | cut -c1-16; done | tr '\n' ' ')"
REF=(--ref cs3)
for k in 0 1 2; do REF+=(--ep "cs3:$k=$C/episodes_T*/cs3_qwen35_9b/*__s$k.jsonl"); done
if [ -z "${ARM:-}" ]; then
  X=(--ep "g40:0=$E/meas_rl9b_g40/runs/sft/episodes_T*/b1rl_qwen35_9b_g40/*__s0.jsonl"
     --ep "rk32:0=$E/meas_rl9b_rk32/runs/sft/episodes_T*/b1rl_qwen35_9b_rk32/*__s0.jsonl")
  OUT=${OUT:-$S/out/seed3_order2}
else
  X=(); for k in 0 1 2; do X+=(--ep "$ARM:$k=$MD/runs/sft/episodes_T*/$METHOD/*__s$k.jsonl"); done
  OUT=${OUT:?OUT unset}
fi
mkdir -p $(dirname $OUT)
$DOPT_PY $S/readout_seed3.py "${REF[@]}" "${X[@]}" --problems $P1 --problems $P2 --problems $P3 --problems $P4 \
  --drop T4_board_0044 --out $OUT
echo "readout_seed3 rc=$?"

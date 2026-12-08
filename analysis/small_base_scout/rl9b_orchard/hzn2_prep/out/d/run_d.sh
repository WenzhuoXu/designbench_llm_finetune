#!/bin/bash
W=/project/community/wxu2
R9=$W/dopt_b1_9b
B=$W/dopt/solvers
H=$R9/harness
S=$R9/hzn_split
D=$W/dopt/data/families
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$S
mkdir -p $S/out_d
cd $S
sha256sum $D/v4.1/T1/heldout.jsonl $D/v4/T2/heldout.jsonl $D/v4.1/T3/heldout.jsonl $D/v4.1/T4/heldout_rev2.jsonl | cut -c1-16 > $S/out_d/problem_sha.txt
HO="--problems $D/v4.1/T1/heldout.jsonl --problems $D/v4/T2/heldout.jsonl --problems $D/v4.1/T3/heldout.jsonl --problems $D/v4.1/T4/heldout_rev2.jsonl"
$DOPT_PY $S/readout_d.py \
  --arm "cs3=$S/heldout_r3/sft/episodes_T*/cs3_qwen35_9b/*__s0.jsonl" \
  --arm "run2_g40=$S/ho_g40/sft/episodes_T*/b1rl_qwen35_9b_g40/*__s0.jsonl" \
  --arm "run2k_g32=$S/ho_rk32/sft/episodes_T*/b1rl_qwen35_9b_rk32/*__s0.jsonl" \
  --arm "rl27b_g24=$S/ho_27g24/b27/episodes_T*/b1rl_qwen38_27b_g24/*__s0.jsonl" \
  $HO --out $S/out_d/readout_d > $S/out_d/readout_d.log 2>&1
echo "readout_d rc=$?" >> $S/out_d/readout_d.log
$DOPT_PY $S/start_mix.py --run run2=$R9/run2 --run run2k=$R9/run2k \
  --ckpt "run2_g40=run2:1-40" --ckpt "run2k_g32=run2:1-24,run2k:25-32" \
  --ckpt "run2_all=run2:1-42" --ckpt "run2k_own=run2k:25-43" \
  --out $S/out_d/start_mix > $S/out_d/start_mix.log 2>&1
echo "start_mix rc=$?" >> $S/out_d/start_mix.log

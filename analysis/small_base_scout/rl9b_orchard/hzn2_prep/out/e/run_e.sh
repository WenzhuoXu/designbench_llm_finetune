#!/bin/bash
W=/project/community/wxu2
R9=$W/dopt_b1_9b
B=$W/dopt/solvers
H=$R9/harness
S=$R9/hzn_split
D=$W/dopt/data/families
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$R9/hzn1:$R9/hzn2:$S
mkdir -p $S/out_e
cd $S
TR="--problems $D/v4/T1/train.jsonl --problems $D/v4/T2/train.jsonl --problems $D/v4/T3/train.jsonl --problems $D/v4/T4/train.jsonl"
ADD="--problems $R9/hzn1/problems_r3add/T1/train_r3add.jsonl --problems $R9/hzn1/problems_r3add/T2/train_r3add.jsonl --problems $R9/hzn1/problems_r3add/T3/train_r3add.jsonl --problems $R9/hzn1/problems_r3add/T4/train_r3add.jsonl"
HO="--problems $D/v4.1/T1/heldout.jsonl --problems $D/v4/T2/heldout.jsonl --problems $D/v4.1/T3/heldout.jsonl --problems $D/v4.1/T4/heldout_rev2.jsonl"
L=$S/out_e/run_e.log
: > $L
$DOPT_PY $S/readout_e.py --mode witness \
  --wfile train=$D/v4/T1/train.jsonl --wfile train=$D/v4/T2/train.jsonl --wfile train=$D/v4/T3/train.jsonl --wfile train=$D/v4/T4/train.jsonl \
  --wfile heldout_v4_witnesses=$D/v4/T1/heldout.jsonl --wfile heldout_v4_witnesses=$D/v4/T2/heldout.jsonl --wfile heldout_v4_witnesses=$D/v4/T3/heldout.jsonl --wfile heldout_v4_witnesses=$D/v4/T4/heldout.jsonl \
  --wfile heldout_record=$D/v4.1/T1/heldout.jsonl --wfile heldout_record=$D/v4/T2/heldout.jsonl --wfile heldout_record=$D/v4.1/T3/heldout.jsonl --wfile heldout_record=$D/v4.1/T4/heldout_rev2.jsonl \
  --out $S/out_e/e_witness >> $L 2>&1; echo "witness rc=$?" >> $L
$DOPT_PY $S/readout_e.py --mode episodes --t4-log $HO \
  --arm "cs3_heldout_record_witness=$S/heldout_r3/sft/episodes_T*/cs3_qwen35_9b/*__s0.jsonl" \
  --arm "cs3_heldout_v4_witness=$S/heldout_r3/sft/episodes_T*/cs3_qwen35_9b/*__s0.jsonl=v4" \
  --out $S/out_e/e_heldout >> $L 2>&1; echo "heldout rc=$?" >> $L
$DOPT_PY $S/readout_e.py --mode episodes --t4-log $TR \
  --arm "cs3_train=$R9/pool_v1_9b/episodes/**/*__cs3_qwen35_9b_merged__s0.jsonl" \
  --out $S/out_e/e_train >> $L 2>&1; echo "train rc=$?" >> $L
$DOPT_PY $S/readout_e.py --mode hzn2 --run $R9/hzn2/run --starts $R9/hzn2/starts_hzn2.jsonl $TR $ADD --out $S/out_e/e_hzn2 >> $L 2>&1; echo "hzn2 rc=$?" >> $L
$DOPT_PY $S/readout_e.py --mode hzn1 --run $R9/hzn1/run --starts $R9/hzn1/starts_hzn1.jsonl $TR $ADD --out $S/out_e/e_hzn1 >> $L 2>&1; echo "hzn1 rc=$?" >> $L

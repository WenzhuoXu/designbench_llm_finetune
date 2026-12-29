#!/bin/bash
# the kit's table scripts on the stored episodes of the three lines: they must give stage 17's stored tables
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; K=$R9/t1w_prep/tabtest_kit; T=$R9/t1w_prep/tabtest
mkdir -p $K $T/state; cp $R9/t1pubw/{REFS_t1pubw.env,T1PUB_SEEDS,a8_tlc17b.py,ep_state.py,pair3_fam_k.py,readouts_t1pubw.sh,tables_t1pubw.sh,ctx0.py} $K/
sed -i "s#\$R9/t1pubw_eval#$T#g; s#/project/community/wxu2/dopt_b1_9b/t1pubw_eval#$T#g; s#\$R9/t1pubw#$K#g" $K/*.sh $K/*.env
l() { mkdir -p $T/meas_$1/runs/sft/episodes_T1pub; ln -sfn $2 $T/meas_$1/runs/sft/episodes_T1pub/$3; }
l tlc17b $R9/tlc17b_eval/meas/runs/sft/episodes_T1pub/tlc17b_qwen35_9b_g112 tlc17b_qwen35_9b_g112
l fcr1g17 $R9/tlc17b_refs/T1pub/fcr1g17 fcr1_qwen35_9b_g17
l cs3 $R9/tlc17b_refs/T1pub/cs3 cs3_qwen35_9b
bash $K/tables_t1pubw.sh > $T/tables.log 2>&1; echo "tables rc $?"
grep -E '^TABLE|^A8|not written' $T/tables.log | cut -c1-1500
diff $T/tables/A8_tlc17b_t1pubw.json $R9/tlc17b_eval/tables/A8_tlc17b.json && echo "A8 equal to the stored one"
/project/community/wxu2/envs/kshot/bin/python -I $K/ctx0.py $T/meas_*/runs/sft/episodes_T1pub/*

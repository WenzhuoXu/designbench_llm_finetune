#!/bin/bash
# readouts_tr.sh EVAL_DIR ARM START_ARM STEP: tables of eval_tr.sh (scripts of d1u_ek/readouts_d1.sh on the 9 training circuits, seeds 0-2).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; X=$R9/d1tr_ek; EVD=$1; ARM=$2; SARM=$3; N=$4
S5=$R9/lab27/step5; S4=$R9/lab27/step4; H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3; PY=$WO/envs/kshot/bin/python
PF=$X/T1pub_train.jsonl; OUT=$EVD/tables; mkdir -p $OUT; TD=$(mktemp -d); trap 'rm -rf $TD' EXIT
A=$EVD/meas/runs/sft/episodes_T1pub/$ARM; S=$EVD/meas_start/runs/sft/episodes_T1pub/$SARM; rc=0
for d in $A $S; do
  n=$(ls $d/*__s[012].jsonl 2>/dev/null | wc -l); o=$($PY -I $X/ep_state.py $d $PF 0-2 2>&1) || { echo "$d: open episodes: $o" | tee $OUT/SHORT.txt; exit 1; }
  [ $n -eq 27 ] || { echo "$d: $n of 27 episodes" | tee $OUT/SHORT.txt; exit 1; }
done
DS="T1pub training circuits (9)"
TITLE="# d1u (step $N) on $DS, seeds 0-2, B 40" $PY -I $S5/readout_s5.py $A $PF $OUT/readout_d1u && echo "TABLE $OUT/readout_d1u.md" || rc=1
TITLE="# fcr1g17 on $DS, seeds 0-2, B 40" $PY -I $S5/readout_s5.py $S $PF $OUT/readout_fcr1g17 && echo "TABLE $OUT/readout_fcr1g17.md" || rc=1
A=fcr1g17 B=d1u TITLE="# d1u minus fcr1g17 on $DS, seeds 0-2" $PY -I $S5/pair_s5.py $OUT/readout_fcr1g17.json $OUT/readout_d1u.json $OUT/pair_d1u_fcr1g17 && echo "TABLE $OUT/pair_d1u_fcr1g17.md" || rc=1
( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
  export DOPT_CODE=$H PYTHONPATH=$X:$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$TD/agf
  mkdir -p $AGF_TMP
  $DOPT_PY $X/pair3_fam_k.py --seeds 0,1,2 --family T1pub --ref "$S/*__s{k}.jsonl" --ref-name fcr1g17 --arm "d1u=$EVD/meas/runs/sft/episodes_T1pub/$ARM/*__s{k}.jsonl" \
    --problems $PF --out $OUT/pair3_d1u_vs_fcr1g17_T1pubtrain \
  && sed -i "1s/on held-out T1pub/on the 9 T1pub training circuits/" $OUT/pair3_d1u_vs_fcr1g17_T1pubtrain.md ) && echo "TABLE $OUT/pair3_d1u_vs_fcr1g17_T1pubtrain.md" || rc=1
python3 ~/rs1_genread/think_heldout.py "d1u=$EVD/meas/runs/sft/episodes_T1pub/$ARM/*.jsonl" "fcr1g17=$S/*.jsonl" > $OUT/think_T1pubtrain.txt && echo "TABLE $OUT/think_T1pubtrain.txt" || rc=1
exit $rc

#!/bin/bash
# check_p6.sh: readouts_imp1.sh run once on stored episodes (CPU; srun --overlap -n 1, nice 19), output in the node's
# /tmp, nothing written to the project tree. Stand-ins: rs1k2 step 17's stored episodes as "imp1" (T1pub, T4, T3 from
# rs1k2_eval; T2pub from path_eval/meas_ref_rs1k2g17), paired with t4d1p step 36's stored episodes as "the start"
# (a START.env written by decide_start_imp1.sh into a scratch run dir: today the fallback) and with cs3's.
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; U=$R9/rs1_prep/up_p6
T=/tmp/p6chk_$$; mkdir -p $T/run $T/tabA $T/tabB
bash $U/decide_start_imp1.sh $T/run > $T/decide.log 2>&1; echo "decide rc=$? ($(tail -n 1 $T/decide.log | cut -c1-300))"
grep -v '^#' $T/run/START.env
# A: T1pub, T4, T3
START_ENV=$T/run/START.env MS=$R9/rs1k2_eval/meas OUT=$T/tabA N=17 ARM=rs1k2_qwen35_9b_g17 FAMS="T1pub T4 T3" \
  bash $U/readouts_imp1.sh > $T/roA.log 2>&1; echo "A rc=$?"; grep -E 'TABLE|not written|skipped|Error|rror:' $T/roA.log | sed "s#$T/##" | cut -c1-200
# B: T2pub with a start that is not the T2pub reference (the pairing note)
sed 's/^START_NAME=.*/START_NAME=rs1k3g99/; s/^REF_NAME=.*/REF_NAME=rs1k3g99/' $T/run/START.env > $T/startB.env
START_ENV=$T/startB.env MS=$R9/path_eval/meas_ref_rs1k2g17 OUT=$T/tabB N=17 ARM=rs1k2_qwen35_9b_g17 FAMS="T2pub" \
  bash $U/readouts_imp1.sh > $T/roB.log 2>&1; echo "B rc=$?"; grep -E 'TABLE|not written|skipped|rror:' $T/roB.log | sed "s#$T/##" | cut -c1-200
ls $T/tabA $T/tabB | tr '\n' ' '; echo
echo "--- pair3 T1pub vs start (head)"; sed -n '1,14p' $T/tabA/pair3_imp1_vs_t4d1pg36_T1pub.md | cut -c1-260
echo "--- pair3 T2pub vs t4d1pg36 (tail)"; tail -n 4 $T/tabB/pair3_imp1_vs_t4d1pg36_T2pub.md | cut -c1-400
echo "--- think"; cat $T/tabA/think_T1pub.txt | cut -c1-200
rm -rf $T

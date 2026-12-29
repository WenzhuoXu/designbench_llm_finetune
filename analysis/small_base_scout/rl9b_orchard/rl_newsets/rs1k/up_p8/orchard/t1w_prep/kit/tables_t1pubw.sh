#!/bin/bash
# tables_t1pubw.sh: the T1pub tables of the re-measurement with stage 17's scripts. Reads episodes only.
# 1. readouts_t1pubw.sh (stage 17's readouts, FAMS=T1pub): readout_<line>_*, pair_tlc17b_<ref>_*, pair3_tlc17b_vs_<ref>_*, think_*; seeds 0-20 and 0-2.
# 2. fcr1g17 - cs3 with the same two scripts.
# 3. A8 for tlc17b: a8_tlc17b.py on a folder with the new T1pub tables and stage 17's stored T4, T2pub, T3 tables (copied, unchanged).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; IK=$R9/t1pubw; EVD=$R9/t1pubw_eval; OUT=$EVD/tables; S5=$R9/lab27/step5; S4=$R9/lab27/step4
H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3; PF=$R9/rs1_prep/heldout/T1pub.jsonl; PY=$WO/envs/kshot/bin/python; OLD=$R9/tlc17b_eval/tables
rc=0; mkdir -p $OUT
N=112 ARM=tlc17b_qwen35_9b_g112 FAMS=T1pub MS=$EVD/meas_tlc17b OUT=$OUT bash $IK/readouts_t1pubw.sh || rc=1
source $IK/REFS_t1pubw.env
TD=$(mktemp -d); trap 'rm -rf $TD' EXIT
for S in 0-20 0-2; do
  K=T1pub; [ $S = 0-2 ] && K=T1pub_s0-2
  A=cs3 B=fcr1g17 TITLE="# fcr1g17 minus cs3 on T1pub held-out (4 problems), seeds $S" $PY -I $S5/pair_s5.py $OUT/readout_cs3_$K.json $OUT/readout_fcr1g17_$K.json $OUT/pair_fcr1g17_cs3_$K \
    && echo "TABLE $OUT/pair_fcr1g17_cs3_$K.md" || rc=1
  ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
    export DOPT_CODE=$H PYTHONPATH=$IK:$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$TD/agf
    mkdir -p $AGF_TMP
    $DOPT_PY $IK/pair3_fam_k.py --seeds $(seq -s, ${S%-*} ${S#*-}) --family T1pub --ref "$CS3_REF_T1pub/*__s{k}.jsonl" --ref-name cs3 --arm "fcr1g17=$START_REF_T1pub/*__s{k}.jsonl" \
      --problems $PF --out $OUT/pair3_fcr1g17_vs_cs3_$K ) && echo "TABLE $OUT/pair3_fcr1g17_vs_cs3_$K.md" || rc=1
done
IN=$EVD/a8_in; rm -rf $IN; mkdir -p $IN
cp $OLD/pair3_tlc17b_vs_{fcr1g17,cs3}_{T2pub,T3,T4}.json $OLD/think_{T4,T2pub,T3}.txt $IN/ && cp $OUT/pair3_tlc17b_vs_{fcr1g17,cs3}_T1pub{,_s0-2}.json $OUT/think_T1pub.txt $IN/ || rc=1
[ ! -e $OUT/SHORT.txt ] || cp $OUT/SHORT.txt $IN/
(cd $IN && md5sum *) > $EVD/state/a8_in.md5
$PY -I $IK/a8_tlc17b.py $R9/t4d1_score/t4rev/finn/t4d1 $IN 112 > $OUT/A8_tlc17b_t1pubw.json.tmp && mv $OUT/A8_tlc17b_t1pubw.json.tmp $OUT/A8_tlc17b_t1pubw.json \
  && echo "TABLE $OUT/A8_tlc17b_t1pubw.json" || rc=1
$PY -I - $OUT/A8_tlc17b_t1pubw.json <<'PY' || rc=1
import json, sys
d = json.load(open(sys.argv[1])); g = lambda r: d["vs"][r].get("T1pub", {})
print("A8 accept", d["accept"], "| i", d.get("i_own_target"), "ii", d.get("ii_think"), "iii", d.get("iii_other_families"), "| T1pub vs fcr1g17", json.dumps({k: g("fcr1g17").get(k) for k in ("total", "a", "b")}),
      "| vs cs3", json.dumps({k: g("cs3").get(k) for k in ("total", "a", "b")}), "| think", d["think_at_budget"], "| missing", d["missing"])
PY
exit $rc

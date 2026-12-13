#!/bin/bash
# lab27 step 6 readouts (stage 86, after the measurement), T1pub only (coordinator 12-13 17:0x): per-episode readouts
# (step 5's readout_s5.py) of the step-6 episodes and of cs3's stored T1pub episodes (drc j3525, Drive copy in
# lab27/step6/cs3_ref/T1pub), the paired step-6 minus cs3 raw quantities (pair_s5.py), then the three-seed paired S_B table
# step 6 - cs3 with the before / after-both-feasible split (step 5's pair3_fam.py = t4pair3.py's numbers under the family's
# name and scale: seed k paired with seed k, (a) = calls before both episodes of a pair are feasible, (b) = calls from then
# on plus the .3 final term; se over problems and over seeds), against data/T1pub_heldout_0e77b22a.jsonl.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; S6=$R9/lab27/step6; S5=$R9/lab27/step5; S4=$R9/lab27/step4
T=${S6_WORK:-$S6/work}; MS=$T/meas
PY=$WO/envs/kshot/bin/python; H6=$R9/lab27/t1c/harness_t1c; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
[ -f $MS/EVAL_DONE ] || { echo "measurement not finished ($MS/EVAL_DONE missing)"; exit 3; }
F=T1pub
X=$MS/runs/sft/episodes_$F/lab27s6_qwen35_9b
PF=$S6/data/T1pub_heldout_0e77b22a.jsonl; D="T1pub held-out (4 circuits)"; CR=$S6/cs3_ref/T1pub
echo "$F: step-6 episodes $(ls $X/*.jsonl 2>/dev/null | wc -l), cs3 episodes $(ls $CR/*.jsonl | wc -l); problems $PF (md5 $(md5sum < $PF | cut -c1-8))"
TITLE="# lab27 step 6 on $D (seeds 0-2, B 40), stored episodes" $PY -I $S5/readout_s5.py $X $PF $MS/readout_s6_$F \
  && TITLE="# cs3 on $D (seeds 0-2, B 40), stored episodes" $PY -I $S5/readout_s5.py $CR $PF $MS/readout_cs3_$F \
  && A=cs3 B=s6 TITLE="# lab27 step 6 minus cs3 on $D" $PY -I $S5/pair_s5.py $MS/readout_cs3_$F.json $MS/readout_s6_$F.json $MS/pair_s6_cs3_$F \
  && echo "TABLE $MS/pair_s6_cs3_$F.md"
( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
  export DOPT_CODE=$H6 PYTHONPATH=$S5:$S4:$H6:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
    DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/lab27s6_ro_agf_$$
  mkdir -p $AGF_TMP
  $DOPT_PY $S5/pair3_fam.py --family T1pub --ref "$CR/*__s{k}.jsonl" --arm "lab27s6=$X/*__s{k}.jsonl" --problems $PF \
    --out $MS/pair3_lab27s6_vs_cs3_T1pub ) && echo "TABLE $MS/pair3_lab27s6_vs_cs3_T1pub.md"

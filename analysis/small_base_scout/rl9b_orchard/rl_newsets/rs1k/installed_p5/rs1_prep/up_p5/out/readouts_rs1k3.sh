#!/bin/bash
# readouts_rs1k3.sh = rs1_prep/readouts_rs1k2.sh (stage 98b's readouts; built from it by up_p5/gen_p5.py) for rs1k3:
# episodes of dopt_b1_9b/rs1k3_eval, tables rs1k3_eval/tables/{readout_rs1k3_<F>, readout_<REF>_<F>,
# pair_rs1k3_<REF>_<F>, pair3_rs1k3_vs_<REF>_<F>} (three-seed paired S_B, total d, (a) before both feasible, (b)
# after, se over problems and over seeds; T4 by lab27 step 4's t4pair3.py, T1pub and T3 by step 5's pair3_fam.py).
# The reference is named by REF_NAME of the start file (rs1k3/START_USED.env: the run's actual start and its stored
# episodes, else the ones stage 98g measured in rs1k3_eval/meas_start); START_ENV=<file> gives another reference
# (rs1k3_prep/REF_cs3_rs1k3.env: cs3).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/rs1k3; EVD=${RS1K3_EVAL:-$R9/rs1k3_eval}
S5=$R9/lab27/step5; S4=$R9/lab27/step4; H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
PY=$WO/envs/kshot/bin/python
MS=${MS:-$EVD/meas}; MSS=$EVD/meas_start; OUT=${OUT:-$EVD/tables}; mkdir -p $OUT
: "${ARM:?ARM (rs1k3 method name) unset}"; SARM=${SARM:-rs1k3start_qwen35_9b}; FAMS=${FAMS:-"T1pub T4 T3"}
unset START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3
source ${START_ENV:-$RUN/START_USED.env}; START_NAME=${START_NAME:-start}; REF=${REF_NAME:-$START_NAME}
rc=0
for F in $FAMS; do
  X=$MS/runs/sft/episodes_$F/$ARM; PF=$P/heldout/$F.jsonl
  v="START_REF_$F"; CR="${!v:-}"; [ -n "$CR" ] || CR=$MSS/runs/sft/episodes_$F/$SARM
  D="$F held-out ($(wc -l < $PF) problems)"
  echo "$F: rs1k3 episodes $(ls $X/*.jsonl 2>/dev/null | wc -l), $REF episodes $(ls $CR/*.jsonl 2>/dev/null | wc -l) ($CR); problems $PF (md5 $(md5sum < $PF | cut -c1-8))"
  TITLE="# rs1k3 (step ${N:-?}) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $X $PF $OUT/readout_rs1k3_$F \
    && TITLE="# $REF (reference of rs1k3) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $CR $PF $OUT/readout_${REF}_$F \
    && A=$REF B=rs1k3 TITLE="# rs1k3 minus $REF on $D" $PY -I $S5/pair_s5.py $OUT/readout_${REF}_$F.json $OUT/readout_rs1k3_$F.json $OUT/pair_rs1k3_${REF}_$F \
    && echo "TABLE $OUT/pair_rs1k3_${REF}_$F.md" || rc=1
  ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
    export DOPT_CODE=$H PYTHONPATH=$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
      DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/rs1k3_ro_agf_$$
    mkdir -p $AGF_TMP
    if [ $F = T4 ]; then
      $DOPT_PY $S4/t4pair3.py --ref "$CR/*__s{k}.jsonl" --arm "rs1k3=$X/*__s{k}.jsonl" --problems $PF \
        --drop T4_board_0044 --out $OUT/pair3_rs1k3_vs_${REF}_$F
    else
      $DOPT_PY $S5/pair3_fam.py --family $F --ref "$CR/*__s{k}.jsonl" --arm "rs1k3=$X/*__s{k}.jsonl" --problems $PF \
        --out $OUT/pair3_rs1k3_vs_${REF}_$F
    fi; r=$?; rm -rf $AGF_TMP; exit $r ) && echo "TABLE $OUT/pair3_rs1k3_vs_${REF}_$F.md" || rc=1
done
exit $rc

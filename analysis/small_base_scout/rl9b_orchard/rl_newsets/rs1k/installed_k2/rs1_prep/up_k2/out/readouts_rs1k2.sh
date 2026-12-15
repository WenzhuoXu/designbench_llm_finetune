#!/bin/bash
# readouts_rs1k2.sh = readouts_rs1k.sh (header below) for rs1k2: episodes of dopt_b1_9b/rs1k2_eval. The reference is
# named by REF_NAME of the start file (cs3: its stored episodes; the run's start is t4d1c step 38), and the tables
# carry that name: rs1k2_eval/tables/{readout_rs1k2_<F>, readout_<REF>_<F>, pair_rs1k2_<REF>_<F>,
# pair3_rs1k2_vs_<REF>_<F>}. START_ENV=<file> FAMS=T4 gives a second reference (rs1_prep/REF2_rs1k2.env).
# readouts_rs1k2.sh = readouts_rs1.sh (header below) for rs1k2: episodes of dopt_b1_9b/rs1k2_eval, tables
# rs1k2_eval/tables/{readout_rs1k2_<F>, readout_start_<F>, pair_rs1k2_start_<F>, pair3_rs1k2_vs_start_<F>}; same scripts,
# held-out files and stored cs3 episodes.
# rs1k2 held-out readouts (stage 98b, after the measurement; CPU, stored episodes): per family (T1pub 4 circuits, T4 v4.2
# 10 problems, T3 10 problems; seeds 0-2, B 40) the per-episode readouts of rs1k2 and of its start model (lab27 step 5's
# readout_s5.py), the paired raw quantities rs1k2 minus start (pair_s5.py), and the three-seed paired S_B table rs1k2 - start
# with the before / after-both-feasible split: seed k paired with seed k, (a) = calls before both episodes of a pair are
# feasible (the stage's target), (b) = calls from then on plus the .3 final term, se over problems and over seeds.
# T4 by lab27 step 4's t4pair3.py as stage 83 ran it; T1pub and T3 by step 5's pair3_fam.py (the same numbers under the
# family's name and scale). The start's episodes: START_REF_<F> of rs1k2/START_USED.env (stored), else the ones stage 98b
# measured (rs1k2_eval/meas_start). T3 is scored on rs1_prep/heldout/T3.jsonl = trace's heldout_ref20261213.jsonl (md5
# 3616ee6f, re-issued `better` references) for rs1k2 and for the start's stored episodes alike.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/rs1k2; EVD=${RS1K2_EVAL:-$R9/rs1k2_eval}
S5=$R9/lab27/step5; S4=$R9/lab27/step4; H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
PY=$WO/envs/kshot/bin/python
MS=${MS:-$EVD/meas}; MSS=$EVD/meas_start; OUT=${OUT:-$EVD/tables}; mkdir -p $OUT
: "${ARM:?ARM (rs1k2 method name) unset}"; SARM=${SARM:-rs1k2start_qwen35_9b}; FAMS=${FAMS:-"T1pub T4 T3"}
unset START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3
source ${START_ENV:-$RUN/START_USED.env}; START_NAME=${START_NAME:-start}; REF=${REF_NAME:-$START_NAME}
rc=0
for F in $FAMS; do
  X=$MS/runs/sft/episodes_$F/$ARM; PF=$P/heldout/$F.jsonl
  v="START_REF_$F"; CR="${!v:-}"; [ -n "$CR" ] || CR=$MSS/runs/sft/episodes_$F/$SARM
  D="$F held-out ($(wc -l < $PF) problems)"
  echo "$F: rs1k2 episodes $(ls $X/*.jsonl 2>/dev/null | wc -l), $REF episodes $(ls $CR/*.jsonl 2>/dev/null | wc -l) ($CR); problems $PF (md5 $(md5sum < $PF | cut -c1-8))"
  TITLE="# rs1k2 (step ${N:-?}) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $X $PF $OUT/readout_rs1k2_$F \
    && TITLE="# $REF (reference of rs1k2) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $CR $PF $OUT/readout_${REF}_$F \
    && A=$REF B=rs1k2 TITLE="# rs1k2 minus $REF on $D" $PY -I $S5/pair_s5.py $OUT/readout_${REF}_$F.json $OUT/readout_rs1k2_$F.json $OUT/pair_rs1k2_${REF}_$F \
    && echo "TABLE $OUT/pair_rs1k2_${REF}_$F.md" || rc=1
  ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
    export DOPT_CODE=$H PYTHONPATH=$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
      DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/rs1k2_ro_agf_$$
    mkdir -p $AGF_TMP
    if [ $F = T4 ]; then
      $DOPT_PY $S4/t4pair3.py --ref "$CR/*__s{k}.jsonl" --arm "rs1k2=$X/*__s{k}.jsonl" --problems $PF \
        --drop T4_board_0044 --out $OUT/pair3_rs1k2_vs_${REF}_$F
    else
      $DOPT_PY $S5/pair3_fam.py --family $F --ref "$CR/*__s{k}.jsonl" --arm "rs1k2=$X/*__s{k}.jsonl" --problems $PF \
        --out $OUT/pair3_rs1k2_vs_${REF}_$F
    fi; r=$?; rm -rf $AGF_TMP; exit $r ) && echo "TABLE $OUT/pair3_rs1k2_vs_${REF}_$F.md" || rc=1
done
exit $rc

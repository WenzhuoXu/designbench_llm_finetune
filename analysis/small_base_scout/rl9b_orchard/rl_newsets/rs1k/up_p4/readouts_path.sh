#!/bin/bash
# readouts_path.sh: readouts of the path's end-of-line reading (stage 98e_evalpath_9b, coordinator 12-15 18:30): the
# checkpoint path stage 3 (t4d1p) stopped at, on the held-out families stage 3 did not train on, T1pub (4 circuits),
# T3 (10 problems) and T2pub (10 problems), seeds 0-2, B 40, stored episodes, CPU. Same scripts as stage 98b's
# readouts_rs1k2.sh (lab27 step 5's readout_s5.py, pair_s5.py, pair3_fam.py), once per reference:
#   cs3       rs1_prep/start_ref/cs3/{T1pub,T3}; T2pub: lab27/step5/cs3_ref/T2pub (drc j3517)
#   lab27s8   rs1_prep/start_ref/lab27s8/{T1pub,T3} (the SFT end of the path); T2pub: measured by the stage
#             (path_eval/meas_ref_lab27s8)
#   rs1k2g17  rs1k2_eval/meas (stage 98b; t4d1p's actual start); T2pub: measured by the stage
#             (path_eval/meas_ref_rs1k2g17)
# Tables in path_eval/tables: readout_t4d1p_<F>, readout_<REF>_<F>, pair_t4d1p_<REF>_<F> (raw quantities, feasible
# counts), pair3_t4d1p_vs_<REF>_<F> (three-seed paired S_B: total d, (a) before both feasible, (b) after, se over
# problems and over seeds), think_<F>.txt (think budget reached per decision, rs1_genread/think_heldout.py).
# A reference without episodes for a family gives a line here and no table. T2pub is scored on the labelled held-out
# file lab27/step5/data/T2pub_v1_heldout_lab.jsonl (md5 d74694f2), as lab27 step 5 was.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; EVD=${PATH_EVAL:-$R9/path_eval}
S5=$R9/lab27/step5; S4=$R9/lab27/step4; H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
PY=$WO/envs/kshot/bin/python
MS=${MS:-$EVD/meas}; OUT=${OUT:-$EVD/tables}; mkdir -p $OUT
: "${ARM:?ARM (t4d1p method name) unset}"; FAMS=${FAMS:-"T1pub T3 T2pub"}; REFS=${REFS:-"cs3 lab27s8 rs1k2g17"}
pfile() { case $1 in T2pub) echo $S5/data/T2pub_v1_heldout_lab.jsonl;; *) echo $P/heldout/$1.jsonl;; esac; }
refdir() {   # REF F
  case $1:$2 in
    cs3:T2pub)      echo $S5/cs3_ref/T2pub;;
    cs3:*)          echo $P/start_ref/cs3/$2;;
    lab27s8:T2pub)  echo $EVD/meas_ref_lab27s8/runs/sft/episodes_T2pub/lab27s8_qwen35_9b;;
    lab27s8:*)      echo $P/start_ref/lab27s8/$2;;
    rs1k2g17:T2pub) echo $EVD/meas_ref_rs1k2g17/runs/sft/episodes_T2pub/rs1k2_qwen35_9b_g17;;
    rs1k2g17:*)     echo $R9/rs1k2_eval/meas/runs/sft/episodes_$2/rs1k2_qwen35_9b_g17;;
  esac
}
rc=0
for F in $FAMS; do
  X=$MS/runs/sft/episodes_$F/$ARM; PF=$(pfile $F)
  nx=$(ls $X/*.jsonl 2>/dev/null | wc -l)
  [ "$nx" -ge 3 ] || { echo "$F: no t4d1p episodes in $X; family skipped"; rc=1; continue; }
  D="$F held-out ($(wc -l < $PF) problems)"
  echo "$F: t4d1p episodes $nx; problems $PF (md5 $(md5sum < $PF | cut -c1-8))"
  TITLE="# t4d1p (step ${N:-?}) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $X $PF $OUT/readout_t4d1p_$F \
    && echo "TABLE $OUT/readout_t4d1p_$F.md" || { rc=1; continue; }
  TH=("t4d1p=$X/*.jsonl")
  for REF in $REFS; do
    CR=$(refdir $REF $F); nr=$(ls $CR/*.jsonl 2>/dev/null | wc -l)
    [ "$nr" -ge 3 ] || { echo "$F vs $REF: no $REF episodes in $CR; table not written"; continue; }
    echo "$F vs $REF: $REF episodes $nr ($CR)"
    TH+=("$REF=$CR/*.jsonl")
    TITLE="# $REF (reference of the path reading) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $CR $PF $OUT/readout_${REF}_$F \
      && A=$REF B=t4d1p TITLE="# t4d1p minus $REF on $D" $PY -I $S5/pair_s5.py $OUT/readout_${REF}_$F.json $OUT/readout_t4d1p_$F.json $OUT/pair_t4d1p_${REF}_$F \
      && echo "TABLE $OUT/pair_t4d1p_${REF}_$F.md" || rc=1
    ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
      export DOPT_CODE=$H PYTHONPATH=$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
        DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/path_ro_agf_$$
      mkdir -p $AGF_TMP
      $DOPT_PY $S5/pair3_fam.py --family $F --ref "$CR/*__s{k}.jsonl" --arm "t4d1p=$X/*__s{k}.jsonl" --problems $PF \
        --out $OUT/pair3_t4d1p_vs_${REF}_$F
      r=$?; rm -rf $AGF_TMP; exit $r ) && echo "TABLE $OUT/pair3_t4d1p_vs_${REF}_$F.md" || rc=1
  done
  python3 ~/rs1_genread/think_heldout.py "${TH[@]}" > $OUT/think_$F.txt.tmp && mv $OUT/think_$F.txt.tmp $OUT/think_$F.txt \
    && echo "TABLE $OUT/think_$F.txt" || rc=1
done
exit $rc

#!/bin/bash
# readouts_gpk1.sh (gpk1, 12-23): sgo1L_s/readouts_sgo1L.sh with every sgo1L / sgo1 name written gpk1.
# readouts_gpk1.sh (gpk1, 12-22): mfr1_prep/readouts_mfr1.sh with every mfr1 name written gpk1.
# readouts_gpk1.sh: readouts of stage 98w_evalgpk1_9b (built from imp1_prep/readouts_imp1.sh, coordinator 12-17 00:30): the checkpoint path stage 6 (gpk1)
# stopped at, on held-out T1pub (4 circuits), T4 v4.2 (10 boards), T3 (10 frames), T2pub (10 airfoils), seeds 0-2,
# B 40, stored episodes, CPU. The readout scripts of stages 98b / 98e (lab27 step 5's readout_s5.py, pair_s5.py,
# pair3_fam.py; T4 by lab27 step 4's t4pair3.py with --drop T4_board_0044), each family against two references:
#   the start   named in gpk1/START_USED.env (REF_NAME, START_REF_<F>): the run's actual start's stored episodes
#               (rs1k3's from stage 98g; on the fallback t4d1p's from stages 98e / 98d). T2pub: the episodes named
#               by START_REF_T2pub / T2PUB_REF_NAME (stage 98e's t4d1p T2pub episodes; when that is not the start,
#               the pairing is named in the table's file name and in a line at its end); a family without a
#               START_REF line: the start's episodes measured by stage 98u (gpk1_eval/meas_start)
#   cs3         rs1_prep/start_ref/cs3/{T1pub,T4,T3}, lab27/step5/cs3_ref/T2pub
#   pkb1g18     gpk1: stage 98k's episodes (PKB1_REF_<F> of gpk1_s5/REFS_gpk1.env)
#   cbr1g7      gpk1: stage 98s's episodes (CBR1_REF_<F> of gpk1_s5/REFS_gpk1.env)
# Tables in gpk1_eval/tables: readout_gpk1_<F>, readout_<REF>_<F>, pair_gpk1_<REF>_<F> (raw quantities, feasible
# counts), pair3_gpk1_vs_<REF>_<F> (three-seed paired raw S_B: total d, (a) before both feasible, (b) after, se over
# problems and over seeds; the reference is named in the table by --ref-name), think_<F>.txt (think budget reached
# per decision, rs1_genread/think_heldout.py). The stage's reading is pair3_gpk1_vs_<start>_T3: raw S_40, (b) against
# the actual start with (a) beside it (owner 12-16 05:40). Episodes of every family: gpk1_eval/meas, harness_rs1.
# A reference without episodes for a family gives a line here and no table.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/gpk1c2; EVD=${GPK1_EVAL:-$R9/gpk1c2_eval}
S5=$R9/lab27/step5; S4=$R9/lab27/step4; H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
PY=$WO/envs/kshot/bin/python
MS=${MS:-$EVD/meas}; MSS=${MSS:-$EVD/meas_start}; OUT=${OUT:-$EVD/tables}; mkdir -p $OUT
: "${ARM:?ARM (gpk1 method name) unset}"; SARM=${SARM:-gpk1start_qwen35_9b}; FAMS=${FAMS:-"T1pub T4 T3 T2pub"}
unset START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3 START_REF_T2pub T2PUB_REF_NAME
source ${START_ENV:-$RUN/START_USED.env}
source $R9/gpk1_s5/REFS_gpk1.env
SN=${REF_NAME:-${START_NAME:-start}}
pfile() { case $1 in T2pub) echo $S5/data/T2pub_v1_heldout_lab.jsonl;; *) echo $P/heldout/$1.jsonl;; esac; }
cs3dir() { case $1 in T2pub) echo $S5/cs3_ref/T2pub;; *) echo $P/start_ref/cs3/$1;; esac; }
rc=0
for F in $FAMS; do
  X=$MS/runs/sft/episodes_$F/$ARM; PF=$(pfile $F)
  nx=$(ls $X/*.jsonl 2>/dev/null | wc -l)
  [ "$nx" -ge 3 ] || { echo "$F: no gpk1 episodes in $X; family skipped"; rc=1; continue; }
  D="$F held-out ($(wc -l < $PF) problems)"
  echo "$F: gpk1 episodes $nx; problems $PF (md5 $(md5sum < $PF | cut -c1-8))"
  TITLE="# gpk1 (step ${N:-?}) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $X $PF $OUT/readout_gpk1_$F \
    && echo "TABLE $OUT/readout_gpk1_$F.md" || { rc=1; continue; }
  TH=("gpk1=$X/*.jsonl")
  v="START_REF_$F"; SDIR="${!v:-}"; SNAME=$SN; NOTE=""
  if [ -z "$SDIR" ]; then SDIR=$MSS/runs/sft/episodes_$F/$SARM   # no stored set: the start measured by stage 98u
  elif [ $F = T2pub ]; then
    SNAME=${T2PUB_REF_NAME:-$SN}
    [ "$SNAME" = "$SN" ] || NOTE="Pairing: the start of gpk1 is $SN, which has no stored held-out T2pub episodes; this table pairs gpk1 with $SNAME (the T2pub episodes of stage 98e, $SDIR)."
  fi
  for k in 1 2 3 4; do
    if [ $k = 1 ]; then REF=$SNAME; CR=$SDIR; NT=$NOTE; elif [ $k = 2 ]; then REF=cs3; CR=$(cs3dir $F); NT=""
    elif [ $k = 3 ]; then v="PKB1_REF_$F"; REF=pkb1g18; CR="${!v:-}"; NT=""
    else v="CBR1_REF_$F"; REF=cbr1g7; CR="${!v:-}"; NT=""; fi
    [ $k = 2 ] && [ "$SNAME" = cs3 ] && continue
    nr=0; [ -n "$CR" ] && nr=$(ls $CR/*.jsonl 2>/dev/null | wc -l)
    [ "$nr" -ge 3 ] || { echo "$F vs $REF: no $REF episodes in '${CR:-no folder named}'; table not written"; continue; }
    echo "$F vs $REF: $REF episodes $nr ($CR)"
    TH+=("$REF=$CR/*.jsonl")
    TITLE="# $REF (reference of gpk1) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $CR $PF $OUT/readout_${REF}_$F \
      && A=$REF B=gpk1 TITLE="# gpk1 minus $REF on $D" $PY -I $S5/pair_s5.py $OUT/readout_${REF}_$F.json $OUT/readout_gpk1_$F.json $OUT/pair_gpk1_${REF}_$F \
      && echo "TABLE $OUT/pair_gpk1_${REF}_$F.md" || rc=1
    ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
      export DOPT_CODE=$H PYTHONPATH=$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
        DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/gpk1_ro_agf_$$
      mkdir -p $AGF_TMP
      if [ $F = T4 ]; then
        $DOPT_PY $S4/t4pair3.py --ref "$CR/*__s{k}.jsonl" --ref-name $REF --arm "gpk1=$X/*__s{k}.jsonl" --problems $PF \
          --drop T4_board_0044 --out $OUT/pair3_gpk1_vs_${REF}_$F
      else
        $DOPT_PY $S5/pair3_fam.py --family $F --ref "$CR/*__s{k}.jsonl" --ref-name $REF --arm "gpk1=$X/*__s{k}.jsonl" --problems $PF \
          --out $OUT/pair3_gpk1_vs_${REF}_$F
      fi; r=$?; rm -rf $AGF_TMP; exit $r ) && echo "TABLE $OUT/pair3_gpk1_vs_${REF}_$F.md" || { rc=1; continue; }
    [ -z "$NT" ] || printf '\n%s\n' "$NT" >> $OUT/pair3_gpk1_vs_${REF}_$F.md
  done
  python3 ~/rs1_genread/think_heldout.py "${TH[@]}" > $OUT/think_$F.txt.tmp && mv $OUT/think_$F.txt.tmp $OUT/think_$F.txt \
    && echo "TABLE $OUT/think_$F.txt" || rc=1
done
exit $rc

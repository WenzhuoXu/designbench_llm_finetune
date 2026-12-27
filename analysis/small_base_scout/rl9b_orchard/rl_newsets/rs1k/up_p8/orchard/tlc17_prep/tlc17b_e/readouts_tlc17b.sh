#!/bin/bash
# readouts_tlc17b.sh (path stage 17, 12-27): stage 14's readouts_gpk1.sh with tlc17b names and two references: fcr1g17 (the run's start,
# REFS_tlc17b.env) and cs3. Tables: readout_*, pair_*, pair3_tlc17b_vs_<REF>_<F> (paired raw S_40: total, (a), (b), se over problems and
# over seeds), think_<F>.txt (think budget reached per decision).
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/tlc17b; EVD=${TLC17B_EVAL:-$R9/tlc17b_eval}
S5=$R9/lab27/step5; S4=$R9/lab27/step4; H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
PY=$WO/envs/kshot/bin/python
MS=${MS:-$EVD/meas}; MSS=${MSS:-$EVD/meas_start}; OUT=${OUT:-$EVD/tables}; mkdir -p $OUT
: "${ARM:?ARM (tlc17b method name) unset}"; SARM=${SARM:-tlc17bstart_qwen35_9b}; FAMS=${FAMS:-"T1pub T4 T3 T2pub"}
unset START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3 START_REF_T2pub T2PUB_REF_NAME
source ${START_ENV:-$RUN/START_USED.env}
source $R9/tlc17b_e/REFS_tlc17b.env
SN=${REF_NAME:-${START_NAME:-start}}
pfile() { case $1 in T2pub) echo $S5/data/T2pub_v1_heldout_lab.jsonl;; *) echo $P/heldout/$1.jsonl;; esac; }
cs3dir() { case $1 in T2pub) echo $S5/cs3_ref/T2pub;; *) echo $P/start_ref/cs3/$1;; esac; }
rc=0
for F in $FAMS; do
  X=$MS/runs/sft/episodes_$F/$ARM; PF=$(pfile $F)
  nx=$(ls $X/*.jsonl 2>/dev/null | wc -l)
  [ "$nx" -ge 3 ] || { echo "$F: no tlc17b episodes in $X; family skipped"; rc=1; continue; }
  D="$F held-out ($(wc -l < $PF) problems)"
  echo "$F: tlc17b episodes $nx; problems $PF (md5 $(md5sum < $PF | cut -c1-8))"
  TITLE="# tlc17b (step ${N:-?}) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $X $PF $OUT/readout_tlc17b_$F \
    && echo "TABLE $OUT/readout_tlc17b_$F.md" || { rc=1; continue; }
  TH=("tlc17b=$X/*.jsonl")
  v="START_REF_$F"; SDIR="${!v:-}"; SNAME=$SN; NOTE=""
  if [ -z "$SDIR" ]; then SDIR=$MSS/runs/sft/episodes_$F/$SARM   # no stored set: the start measured by stage 98u
  elif [ $F = T2pub ]; then
    SNAME=${T2PUB_REF_NAME:-$SN}
    [ "$SNAME" = "$SN" ] || NOTE="Pairing: the start of tlc17b is $SN, which has no stored held-out T2pub episodes; this table pairs tlc17b with $SNAME (the T2pub episodes of stage 98e, $SDIR)."
  fi
  for k in 1 2; do
    if [ $k = 1 ]; then REF=$SNAME; CR=$SDIR; NT=$NOTE; else REF=cs3; CR=$(cs3dir $F); NT=""; fi
    [ $k = 2 ] && [ "$SNAME" = cs3 ] && continue
    nr=0; [ -n "$CR" ] && nr=$(ls $CR/*.jsonl 2>/dev/null | wc -l)
    [ "$nr" -ge 3 ] || { echo "$F vs $REF: no $REF episodes in '${CR:-no folder named}'; table not written"; continue; }
    echo "$F vs $REF: $REF episodes $nr ($CR)"
    TH+=("$REF=$CR/*.jsonl")
    TITLE="# $REF (reference of tlc17b) on $D, seeds 0-2, B 40, stored episodes" $PY -I $S5/readout_s5.py $CR $PF $OUT/readout_${REF}_$F \
      && A=$REF B=tlc17b TITLE="# tlc17b minus $REF on $D" $PY -I $S5/pair_s5.py $OUT/readout_${REF}_$F.json $OUT/readout_tlc17b_$F.json $OUT/pair_tlc17b_${REF}_$F \
      && echo "TABLE $OUT/pair_tlc17b_${REF}_$F.md" || rc=1
    ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
      export DOPT_CODE=$H PYTHONPATH=$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
        DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/tlc17b_ro_agf_$$
      mkdir -p $AGF_TMP
      if [ $F = T4 ]; then
        $DOPT_PY $S4/t4pair3.py --ref "$CR/*__s{k}.jsonl" --ref-name $REF --arm "tlc17b=$X/*__s{k}.jsonl" --problems $PF \
          --drop T4_board_0044 --out $OUT/pair3_tlc17b_vs_${REF}_$F
      else
        $DOPT_PY $S5/pair3_fam.py --family $F --ref "$CR/*__s{k}.jsonl" --ref-name $REF --arm "tlc17b=$X/*__s{k}.jsonl" --problems $PF \
          --out $OUT/pair3_tlc17b_vs_${REF}_$F
      fi; r=$?; rm -rf $AGF_TMP; exit $r ) && echo "TABLE $OUT/pair3_tlc17b_vs_${REF}_$F.md" || { rc=1; continue; }
    [ -z "$NT" ] || printf '\n%s\n' "$NT" >> $OUT/pair3_tlc17b_vs_${REF}_$F.md
  done
  python3 ~/rs1_genread/think_heldout.py "${TH[@]}" > $OUT/think_$F.txt.tmp && mv $OUT/think_$F.txt.tmp $OUT/think_$F.txt \
    && echo "TABLE $OUT/think_$F.txt" || rc=1
done
exit $rc

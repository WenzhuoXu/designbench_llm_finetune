#!/bin/bash
# t1pubw (12-29): the same text; IK, EVD, the reference file and DOPT_AGFEAS name the re-measurement of T1pub (FAMS=T1pub).
# readouts_tlc17b.sh (path stage 17, 12-27; T1pub on seeds 0..K-1, K in T1PUB_SEEDS): stage 14's readouts_gpk1.sh with tlc17b names and two references: fcr1g17 (the
# run's start, REFS_t1pubw.env) and cs3. T1pub is read twice, on all its seeds (names ..._T1pub) and on seeds 0-2 alone (..._T1pub_s0-2);
# T4, T3, T2pub on seeds 0-2. Tables: readout_*, pair_*, pair3_tlc17b_vs_<REF>_<F> (paired raw S_40: total, (a), (b), se over problems and
# over seeds; T1pub, T2pub and T3 also each line alone with its feasible counts), think_<F>.txt (think budget reached per decision).
# A family is read only when every tlc17b episode of its set is there and none has failed (ep_state.py; the log names the others). A set whose
# reference lacks an episode or holds a failed one is not written either; rerun eval_tlc17b.sh once it is there: with
# meas/EVAL_DONE present it serves nothing and rewrites the tables only.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/tlc17b; EVD=${TLC17B_EVAL:-$R9/t1pubw_eval}; IK=$R9/t1pubw
S5=$R9/lab27/step5; S4=$R9/lab27/step4; H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
PY=$WO/envs/kshot/bin/python
MS=${MS:-$EVD/meas}; MSS=${MSS:-$EVD/meas_start}; OUT=${OUT:-$EVD/tables}; mkdir -p $OUT
: "${ARM:?ARM (tlc17b method name) unset}"; SARM=${SARM:-tlc17bstart_qwen35_9b}; FAMS=${FAMS:-"T1pub T4 T3 T2pub"}
unset START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3 START_REF_T2pub T2PUB_REF_NAME CS3_REF_T1pub
source ${START_ENV:-$RUN/START_USED.env}
source $IK/REFS_t1pubw.env
SN=${REF_NAME:-${START_NAME:-start}}
TD=$(mktemp -d); trap 'rm -rf $TD' EXIT
pfile() { case $1 in T2pub) echo $S5/data/T2pub_v1_heldout_lab.jsonl;; *) echo $P/heldout/$1.jsonl;; esac; }
cs3dir() { case $1 in T1pub) echo $CS3_REF_T1pub;; T2pub) echo $S5/cs3_ref/T2pub;; *) echo $P/start_ref/cs3/$1;; esac; }
T1K=$(tr -dc 0-9 < $IK/T1PUB_SEEDS); T1A=0-$((T1K - 1))
T1SHA=1c4d2be3      # rs1_prep/heldout/T1pub.jsonl, the record scale of the stored pair tables: every T1pub episode is rescored against it
seeds_of() { local n=0 k; for k in $(seq ${2%-*} ${2#*-}); do n=$((n + $(ls $1/*__s$k.jsonl 2>/dev/null | wc -l))); done; echo $n; }
open_of() {   # DIR PROBLEMS SEEDS: the missing and failed episodes in one line, empty when the set is complete
  local o e=0; o=$($PY -I $IK/ep_state.py $1 $2 $3 2>&1) || e=$?
  [ $e -eq 0 ] || echo "$o" | paste -sd";" | sed "s/;/; /g"; }
pick() {   # DIR SEEDS NAME: a folder with these seeds only
  local d=$TD/$3 k; mkdir -p $d; for k in $(seq ${2%-*} ${2#*-}); do ln -sf $1/*__s$k.jsonl $d/; done; echo $d; }
rc=0; rm -f $OUT/SHORT.txt      # the sets not read, with their counts (a8_tlc17b.py lists them)
for FS in $(for F in $FAMS; do [ $F = T1pub ] && echo "T1pub:$T1A T1pub:0-2" || echo $F:0-2; done); do
  F=${FS%%:*}; S=${FS##*:}; K=$F; [ $FS = T1pub:0-2 ] && K=T1pub_s0-2
  LIST=$(seq -s, ${S%-*} ${S#*-})
  X=$MS/runs/sft/episodes_$F/$ARM; PF=$(pfile $F)
  [ $F != T1pub ] || [ "$(sha256sum < $PF | cut -c1-8)" = $T1SHA ] || { echo "$K: $PF is not sha256 $T1SHA; family skipped"; rc=1; continue; }
  NP=$(wc -l < $PF); need=$(( NP * (${S#*-} + 1) ))
  nx=$(seeds_of $X $S)
  op=$(open_of $X $PF $S)
  [ "$nx" -eq "$need" ] && [ -z "$op" ] || { echo "$K: $nx of $need tlc17b episodes (seeds $S) in $X; tables not written; $op" | tee -a $OUT/SHORT.txt; rc=1; continue; }
  D="$F held-out ($NP problems)"
  echo "$K: tlc17b episodes $nx of $need; problems $PF (md5 $(md5sum < $PF | cut -c1-8))"
  TITLE="# tlc17b (step ${N:-?}) on $D, seeds $S, B 40, stored episodes" $PY -I $S5/readout_s5.py $(pick $X $S $K/tlc17b) $PF $OUT/readout_tlc17b_$K \
    && echo "TABLE $OUT/readout_tlc17b_$K.md" || { rc=1; continue; }
  TH=("tlc17b=$TD/$K/tlc17b/*.jsonl")
  for REF in $SN cs3; do
    if [ $REF = cs3 ]; then CR=$(cs3dir $F); else v="START_REF_$F"; CR="${!v:-}"; [ -n "$CR" ] || CR=$MSS/runs/sft/episodes_$F/$SARM; fi
    nr=$(seeds_of $CR $S)
    op=$(open_of $CR $PF $S)
    [ "$nr" -eq "$need" ] && [ -z "$op" ] || { echo "$K vs $REF: $nr of $need $REF episodes (seeds $S) in $CR; table not written; $op" | tee -a $OUT/SHORT.txt; rc=1; continue; }
    echo "$K vs $REF: $REF episodes $nr ($CR)"
    TH+=("$REF=$TD/$K/$REF/*.jsonl")
    TITLE="# $REF (reference of tlc17b) on $D, seeds $S, B 40, stored episodes" $PY -I $S5/readout_s5.py $(pick $CR $S $K/$REF) $PF $OUT/readout_${REF}_$K \
      && A=$REF B=tlc17b TITLE="# tlc17b minus $REF on $D, seeds $S" $PY -I $S5/pair_s5.py $OUT/readout_${REF}_$K.json $OUT/readout_tlc17b_$K.json $OUT/pair_tlc17b_${REF}_$K \
      && echo "TABLE $OUT/pair_tlc17b_${REF}_$K.md" || rc=1
    ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
      export DOPT_CODE=$H PYTHONPATH=$IK:$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
        DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$TD/agf
      mkdir -p $AGF_TMP
      if [ $F = T4 ]; then
        $DOPT_PY $S4/t4pair3.py --ref "$CR/*__s{k}.jsonl" --ref-name $REF --arm "tlc17b=$X/*__s{k}.jsonl" --problems $PF \
          --drop T4_board_0044 --out $OUT/pair3_tlc17b_vs_${REF}_$K
      else
        $DOPT_PY $IK/pair3_fam_k.py --seeds $LIST --family $F --ref "$CR/*__s{k}.jsonl" --ref-name $REF --arm "tlc17b=$X/*__s{k}.jsonl" \
          --problems $PF --out $OUT/pair3_tlc17b_vs_${REF}_$K
      fi ) && echo "TABLE $OUT/pair3_tlc17b_vs_${REF}_$K.md" || rc=1
  done
  python3 ~/rs1_genread/think_heldout.py "${TH[@]}" > $OUT/think_$K.txt.tmp && mv $OUT/think_$K.txt.tmp $OUT/think_$K.txt \
    && echo "TABLE $OUT/think_$K.txt" || rc=1
done
exit $rc

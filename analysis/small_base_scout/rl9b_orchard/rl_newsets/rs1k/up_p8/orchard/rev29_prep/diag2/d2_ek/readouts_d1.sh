#!/bin/bash
# readouts_d1.sh (review of 12-29, JOB1_SPEC_final.md 4.3; from d1_ek, from gst18_ek/readouts_gst18.sh): the paired tables of @RUN@ against fcr1g17, cs3 and tlc17b (REFS_d1.env).
# Sets: T1pub seeds 0-20 (tables ..._T1pub) and 0-2; T4 seeds 0-8 and 0-2; T2pub seeds 0-5 and 0-2; T3 seeds 0-2. tlc17b has T4 and T2pub on seeds 0-2 only.
# Tables: readout_*, pair_*, pair3_@A@_vs_<REF>_<SET> (raw S_40: total, (a), (b), se over problems and over seeds, each line alone with its feasible counts),
# think_<SET>.txt (think budget reached per decision). A set with a missing or failed episode is not written and is named in SHORT.txt.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; P=$R9/rs1_prep; RUN=$R9/@RUN@; EVD=${D1_EVAL:-$R9/@A@_eval}; IK=$R9/@A@_ek
S5=$R9/lab27/step5; S4=$R9/lab27/step4; H=$R9/harness_rs1; SEED3=$R9/rl9beval_orch/drc/rl9beval/seed3
PY=$WO/envs/kshot/bin/python
MS=${MS:-$EVD/meas}; MSS=${MSS:-$EVD/meas_start}; OUT=${OUT:-$EVD/tables}; mkdir -p $OUT
: "${ARM:?ARM (@A@ method name) unset}"; SARM=${SARM:-@A@start_qwen35_9b}; FAMS=${FAMS:-"T1pub T4 T3 T2pub"}
unset START_NAME REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3 START_REF_T2pub T2PUB_REF_NAME CS3_REF_T1pub
source ${START_ENV:-$RUN/START_USED.env}
source $IK/REFS_d1.env
SN=${REF_NAME:-${START_NAME:-start}}
TD=$(mktemp -d); trap 'rm -rf $TD' EXIT
pfile() { case $1 in T1pub) echo $R9/rs1_prep/heldout/T1pub.jsonl;; T2pub) echo $S5/data/T2pub_v1_heldout_lab.jsonl;; *) echo $P/heldout/$1.jsonl;; esac; }
cs3dir() { local v="CS3_REF_$1"; echo "${!v}"; }
T1K=$(tr -dc 0-9 < $IK/T1PUB_SEEDS); T1A=0-$((T1K - 1))
T1SHA=1c4d2be3      # rs1_prep/heldout/T1pub.jsonl
seeds_of() { local n=0 k; for k in $(seq ${2%-*} ${2#*-}); do n=$((n + $(ls $1/*__s$k.jsonl 2>/dev/null | wc -l))); done; echo $n; }
open_of() {   # DIR PROBLEMS SEEDS: the missing and failed episodes in one line, empty when the set is complete
  local o e=0; o=$($PY -I $IK/ep_state.py $1 $2 $3 2>&1) || e=$?
  [ $e -eq 0 ] || echo "$o" | paste -sd";" | sed "s/;/; /g"; }
pick() {   # DIR SEEDS NAME: a folder with these seeds only
  local d=$TD/$3 k; mkdir -p $d; for k in $(seq ${2%-*} ${2#*-}); do ln -sf $1/*__s$k.jsonl $d/; done; echo $d; }
rc=0; rm -f $OUT/SHORT.txt      # the sets not read, with their counts (a8_@A@.py lists them)
for FS in $(for F in $FAMS; do case $F in T1pub) echo "T1pub:$T1A T1pub:0-2" ;; T4) echo "T4:0-8 T4:0-2" ;; T2pub) echo "T2pub:0-5 T2pub:0-2" ;; T3) echo T3:0-2 ;; esac; done); do
  F=${FS%%:*}; S=${FS##*:}; K=$F; [ $F != T3 ] && [ $S = 0-2 ] && K=${F}_s0-2
  LIST=$(seq -s, ${S%-*} ${S#*-})
  X=$MS/runs/sft/episodes_$F/$ARM; PF=$(pfile $F)
  [ $F != T1pub ] || [ "$(sha256sum < $PF | cut -c1-8)" = $T1SHA ] || { echo "$K: $PF is not sha256 $T1SHA; family skipped"; rc=1; continue; }
  NP=$(wc -l < $PF); need=$(( NP * (${S#*-} + 1) ))
  nx=$(seeds_of $X $S)
  op=$(open_of $X $PF $S)
  [ "$nx" -eq "$need" ] && [ -z "$op" ] || { echo "$K: $nx of $need @A@ episodes (seeds $S) in $X; tables not written; $op" | tee -a $OUT/SHORT.txt; rc=1; continue; }
  D="$F held-out ($NP problems)"
  echo "$K: @A@ episodes $nx of $need; problems $PF (md5 $(md5sum < $PF | cut -c1-8))"
  TITLE="# @A@ (step ${N:-?}) on $D, seeds $S, B 40, stored episodes" $PY -I $S5/readout_s5.py $(pick $X $S $K/@A@) $PF $OUT/readout_@A@_$K \
    && echo "TABLE $OUT/readout_@A@_$K.md" || { rc=1; continue; }
  TH=("@A@=$TD/$K/@A@/*.jsonl")
  for REF in $SN cs3 tlc17b; do
    [ $REF = tlc17b ] && case $K in T4|T2pub) continue ;; esac
    if [ $REF = cs3 ]; then CR=$(cs3dir $F); elif [ $REF = tlc17b ]; then CR=$(ref3dir $F); else v="START_REF_$F"; CR="${!v:-}"; [ -n "$CR" ] || CR=$MSS/runs/sft/episodes_$F/$SARM; fi
    nr=$(seeds_of $CR $S)
    op=$(open_of $CR $PF $S)
    [ "$nr" -eq "$need" ] && [ -z "$op" ] || { echo "$K vs $REF: $nr of $need $REF episodes (seeds $S) in $CR; table not written; $op" | tee -a $OUT/SHORT.txt; rc=1; continue; }
    echo "$K vs $REF: $REF episodes $nr ($CR)"
    TH+=("$REF=$TD/$K/$REF/*.jsonl")
    TITLE="# $REF (reference of @A@) on $D, seeds $S, B 40, stored episodes" $PY -I $S5/readout_s5.py $(pick $CR $S $K/$REF) $PF $OUT/readout_${REF}_$K \
      && A=$REF B=@A@ TITLE="# @A@ minus $REF on $D, seeds $S" $PY -I $S5/pair_s5.py $OUT/readout_${REF}_$K.json $OUT/readout_@A@_$K.json $OUT/pair_@A@_${REF}_$K \
      && echo "TABLE $OUT/pair_@A@_${REF}_$K.md" || rc=1
    ( source $WO/dopt/solvers/env.sh; source $WO/dopt/solvers/env_pinned.sh
      export DOPT_CODE=$H PYTHONPATH=$IK:$S5:$S4:$H:$SEED3 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
        DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$TD/agf
      mkdir -p $AGF_TMP
        $DOPT_PY $IK/pair3_fam_k.py --seeds $LIST --family $F --ref "$CR/*__s{k}.jsonl" --ref-name $REF --arm "@A@=$X/*__s{k}.jsonl" \
          --problems $PF --out $OUT/pair3_@A@_vs_${REF}_$K ) && echo "TABLE $OUT/pair3_@A@_vs_${REF}_$K.md" || rc=1
  done
  python3 ~/rs1_genread/think_heldout.py "${TH[@]}" > $OUT/think_$K.txt.tmp && mv $OUT/think_$K.txt.tmp $OUT/think_$K.txt \
    && echo "TABLE $OUT/think_$K.txt" || rc=1
done
exit $rc

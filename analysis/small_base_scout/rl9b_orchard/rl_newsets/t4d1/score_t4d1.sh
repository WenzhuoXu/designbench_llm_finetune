#!/bin/bash
# t4d1: the stdeval session's scorer (kit t4d1_score.py, unchanged) on stored T4 v4.2 held-out episodes; CPU only, every
# solve uncharged. The scorer finds its inputs relative to its own path (<root>/t4rev/finn/t4d1/t4d1_score.py reads
# <root>/t4rev/v42_final/heldout.jsonl and writes beside itself), so the drc layout is rebuilt under SCD with a link to
# the kit file; one SCD serves every arm (finishes are keyed by problem and design, so an arm scored twice costs nothing).
#   score_t4d1.sh ARM 'EPISODE_GLOB' [REF]     extract + finish (WORKERS processes) + score; with REF: the paired table
# Files: $SCD/t4rev/finn/t4d1/{ext_ARM.json, out/<problem>/<design key>.json, score_ARM.json, pair_ARM_REF.json},
#        $SCD/tables/score_ARM[_vs_REF].md (the scorer's printed tables).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/t4d1_prep
source $P/SPEC.env
SCD=${SCD:-$R9/t4d1_score}; KIT=$P/kit; SITE=$P/site; HARN=$R9/harness_rs1
ARM=$1; GLOB=$2; REF=${3:-}
L=$SCD/t4rev/finn/t4d1
mkdir -p $L $SCD/t4rev/v42_final $SCD/tables $SCD/logs
[ "$(md5sum < $HELDOUT_T4 | cut -c1-8)" = "$HELDOUT_T4_MD5" ] || { echo "ABORT: $HELDOUT_T4 md5 is not $HELDOUT_T4_MD5"; exit 2; }
[ -s $SCD/t4rev/v42_final/heldout.jsonl ] || { cp $HELDOUT_T4 $SCD/t4rev/v42_final/.h.tmp && mv $SCD/t4rev/v42_final/.h.tmp $SCD/t4rev/v42_final/heldout.jsonl; }
[ -e $L/t4d1_score.py ] || ln -s $KIT/t4d1_score.py $L/t4d1_score.py
source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
export DOPT_CODE=$HARN PYTHONPATH=$HARN:$KIT:$SITE PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${DOPT_PYTHON:-$DOPT_PY}
export WORKERS=${WORKERS:-$(( $(nproc) > 4 ? $(nproc) - 4 : 4 ))}
if [ ! -s $L/score_$ARM.json ]; then
  $PY $L/t4d1_score.py extract $ARM "$GLOB" > $SCD/logs/extract_$ARM.log 2>&1 || { echo "ABORT: extract $ARM ($(tail -1 $SCD/logs/extract_$ARM.log | cut -c1-200))"; exit 3; }
  $PY $L/t4d1_score.py finish $ARM > $SCD/logs/finish_$ARM.log 2>&1 || { echo "ABORT: finish $ARM ($(tail -1 $SCD/logs/finish_$ARM.log | cut -c1-200))"; exit 3; }
fi
T=$SCD/tables/score_$ARM${REF:+_vs_$REF}.md
$PY $L/t4d1_score.py score $ARM $REF > $T.tmp 2> $SCD/logs/score_$ARM.err && mv $T.tmp $T || { echo "ABORT: score $ARM ($(tail -1 $SCD/logs/score_$ARM.err | cut -c1-200))"; exit 3; }
echo "TABLE $T ($(grep -c . $T) lines; $(tail -1 $SCD/logs/finish_$ARM.log 2>/dev/null | cut -c1-60))"

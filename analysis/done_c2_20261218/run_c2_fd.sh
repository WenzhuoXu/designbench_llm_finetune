#!/bin/bash
# T1pub / T2pub finishes of criterion 2 on trace CPU with the adopted black-box finisher, file of record
# /trace/scratch/biosimmlab/wxu2/dopt/t4r2/finn/fin_fd.py (FINISHER_NEWSETS_20261213.md), run as run_t1.sh / run_t2.sh run it.
# usage: run_c2_fd.sh TAG      TAG d0 builds the design0 leaders here; any other TAG (9b, 27b) reads
#        leaders/<FAM>_<TAG>.json built on drc by t4rev/finn/leaders.py and copied here.
# Finishes the last leader of every episode (the design held at call B), one fin_fd driver per episode, all at once.
set -uo pipefail
TAG=${1:?tag}
D=/trace/scratch/biosimmlab/wxu2/dopt
W=$D/done_c2; cd $W
PY=$D/envs/harness/bin/python
FD=$D/t4r2/finn/fin_fd.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 AGF_TMP=/tmp
declare -A PF=([T1pub]=$D/data/families/t1pub_v1/heldout.jsonl [T2pub]=$D/data/families/t2pub_v1/heldout.jsonl)
declare -A MD=([T1pub]=0e77b22a [T2pub]=d74694f2)
declare -A NW=([T1pub]=${T1_WORKERS:-6} [T2pub]=1)
mkdir -p leaders logs out
for FAM in T1pub T2pub; do
  [ "$(md5sum ${PF[$FAM]} | cut -c1-8)" = ${MD[$FAM]} ] || { echo "ABORT: $FAM problem file md5"; exit 3; }
  [ $TAG = d0 ] && $PY code/mk_leaders_c2.py $FAM ${PF[$FAM]} leaders/${FAM}_d0.json
done
for FAM in T1pub T2pub; do
  L=leaders/${FAM}_$TAG.json
  $PY -c "import json,sys; [print(e['episode'], len(e['leaders'])-1) for e in json.load(open(sys.argv[1])) if e['leaders']]" $L \
    > logs/tasks_${FAM}_$TAG.txt
  echo "$FAM $TAG tasks $(wc -l < logs/tasks_${FAM}_$TAG.txt) start $(date +%s)"
  ( WORKERS=${NW[$FAM]} xargs -P 64 -L 1 sh -c \
      "$PY $FD $FAM ${PF[$FAM]} $L out/${FAM}_$TAG \$0 \$1 >> logs/${FAM}_${TAG}_\$0.log 2>&1" < logs/tasks_${FAM}_$TAG.txt
    echo "$FAM $TAG DONE $(date +%s) files $(ls out/${FAM}_$TAG/*.json 2>/dev/null | grep -v calls | wc -l)" ) &
done
wait
echo ALL DONE $TAG

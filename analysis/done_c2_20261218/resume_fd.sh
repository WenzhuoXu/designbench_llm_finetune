#!/bin/bash
# resume_fd.sh FAM TAG : restart every finish of logs/tasks_<FAM>_<TAG>.txt that has no result file yet, with the
# finisher's own exact-replay restart fin_fd_r.py (t4r2/finn, as run_t1r.sh uses it): the call log already in
# out/<FAM>_<TAG> is the store of solver answers; the run replays its own path and continues where they end.
set -uo pipefail
FAM=${1:?fam}; TAG=${2:?tag}
D=/trace/scratch/biosimmlab/wxu2/dopt
W=$D/done_c2; cd $W
PY=$D/envs/harness/bin/python
FR=$D/t4r2/finn/fin_fd_r.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 AGF_TMP=/tmp
declare -A PF=([T1pub]=$D/data/families/t1pub_v1/heldout.jsonl [T2pub]=$D/data/families/t2pub_v1/heldout.jsonl)
declare -A NW=([T1pub]=${T1_WORKERS:-6} [T2pub]=1)
L=leaders/${FAM}_$TAG.json
O=out/${FAM}_$TAG
: > logs/resume_${FAM}_$TAG.txt
while read EP IDX; do
  [ -f $O/${EP}__L$(printf %02d $IDX).json ] && continue
  echo "$EP $IDX" >> logs/resume_${FAM}_$TAG.txt
done < logs/tasks_${FAM}_$TAG.txt
echo "$FAM $TAG resume tasks $(wc -l < logs/resume_${FAM}_$TAG.txt) start $(date +%s)"
WORKERS=${NW[$FAM]} xargs -P 64 -L 1 sh -c \
  "$PY $FR $FAM ${PF[$FAM]} $L $O \$0 \$1 >> logs/${FAM}_${TAG}_\$0.r.log 2>&1" < logs/resume_${FAM}_$TAG.txt
echo "$FAM $TAG resume DONE $(date +%s) files $(ls $O/*.json 2>/dev/null | grep -v calls | wc -l)"

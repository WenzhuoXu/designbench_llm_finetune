#!/bin/bash
# phase C again (bridge_select2.py, wider leak rule) on the stored phase-B files of gpk1_build/bridge -> gpk1_build/bridge2
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; B=$R9/gpk1_build; O=$B/bridge; O2=$B/bridge2; H=$R9/harness_rs1; I=$R9/impl_sgo1b
SOLV=$W/dopt/solvers; DPY=$SOLV/bin/python_pinned; U=$R9/gpk1_up/r3
[ ! -e $O2 ] || { echo "$O2 exists"; exit 2; }
mkdir -p $O2.tmp/logs
cp $U/bridge_select2.py $O2.tmp/
( export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh; B=$R9/gpk1_build
  export PYTHONPATH=$H:$I PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
  exec $DPY $O2.tmp/bridge_select2.py $B/x1/turns.jsonl $O/render.jsonl $O/gen $O2.tmp ) > $O2.tmp/logs/select.log 2>&1
tail -1 $O2.tmp/logs/select.log
( cd $O2.tmp && md5sum bridge_select2.py bridges.jsonl fixed_27b.jsonl bridge_report.json > MD5SUMS )
cp $O/MODEL_USED.txt $O2.tmp/
echo "phase C again with bridge_select2.py on gpk1_build/bridge/{render.jsonl,gen}: $(date '+%F %T')" > $O2.tmp/SOURCE.txt
date > $O2.tmp/DONE
mv $O2.tmp $O2
ls $O2

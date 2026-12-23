#!/bin/bash
# bridge selection rerun with LEAK4 (bridge_select3b.py) on bridge3's generations -> gpk1_build/bridge3s (new dir; bridge3 untouched)
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; U=$R9/gpk1_up/s5
C=$R9/gpk1_bcode3b; O=$R9/gpk1_build/bridge3s
[ ! -e $C ] && [ ! -e $O ] || { echo "exists: $C or $O"; exit 2; }
if grep -lI $'\r' $U/bridge_select3b.py $U/run_sel3b.sh; then echo CR; exit 2; fi
mkdir -p $C.tmp && cp $U/bridge_select3b.py $U/run_sel3b.sh $C.tmp/ && (cd $C.tmp && md5sum * > MD5SUMS) && mv $C.tmp $C
mkdir -p $O.tmp
( export DOPT_CODE=$R9/harness_rs1; source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  B=$R9/gpk1_build; export PYTHONPATH=$R9/harness_rs1:$R9/impl_sgo1b PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
  cd $O.tmp && $W/dopt/solvers/bin/python_pinned $C/bridge_select3b.py $B/x1/turns.jsonl $B/bridge3/render.jsonl $B/bridge3/gen $O.tmp ) > $O.tmp/select.log 2>&1
cp $R9/gpk1_build/bridge3/MODEL_USED.txt $O.tmp/
echo "bridge_select3b.py (LEAK4) on gpk1_build/bridge3/{render.jsonl,gen}; $(md5sum $C/bridge_select3b.py)" > $O.tmp/SOURCE.txt
date > $O.tmp/DONE
mv $O.tmp $O
tail -1 $O/select.log | cut -c1-1500
~/bin/gbk.sh $O orchard/project/dopt_b1_9b/gpk1_build/bridge3s keep > $O/backup.log 2>&1 && echo backed up || echo "backup failed (files kept)"

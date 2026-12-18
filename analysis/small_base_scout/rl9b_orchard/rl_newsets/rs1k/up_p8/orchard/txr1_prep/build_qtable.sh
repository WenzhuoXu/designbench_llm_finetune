#!/bin/bash
# txr1: record levels of the T1pub repair join -> impl_txr1/configs/q_table_txr1.json; import check of the new modules
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; I=$R9/impl_txr1
python3 $I/scripts/q_table_txr1.py $R9/pool_pkb1 $I/configs/q_table_txr1.json || exit 1
FPY=$W/dopt/solvers/bin/python_pinned
source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
PYTHONNOUSERSITE=1 PYTHONPATH=$R9/t4d1_prep/site:$R9/t4d1_prep/kit:$R9/harness_rs1:$I $FPY -c "
import os, json
os.environ['DOPT_T1P_QTABLE'] = '$I/configs/q_table_txr1.json'
from dopt_rl import t1tree, harness_worker, pkval
t = t1tree.q_table()
from dopt.score import q_of
for pid in sorted(t['ordinary']):
    o, b = t['ordinary'][pid], t['better'][pid]
    pr = {'problem_id': pid, 'objective': {'direction': 'max'}}
    print(pid, 'q(o)', t1tree.q_join(pr, o), 'q(b)', t1tree.q_join(pr, b), 'q(mid)', round(t1tree.q_join(pr, (o + b) / 2), 3))
print('imports ok')
"
echo QTABLE_DONE

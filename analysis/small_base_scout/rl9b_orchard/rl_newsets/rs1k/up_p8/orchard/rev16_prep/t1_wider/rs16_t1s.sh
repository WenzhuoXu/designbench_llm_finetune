#!/bin/bash
# rs16_t1s.sh TASKS OUT WORKERS : rs16_t1s.py under the training node's solver bundle
R9=/project/community/wxu2/dopt_b1_9b; B=/project/community/wxu2/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export TMPDIR=/tmp/rs16_t1s_$$; mkdir -p $TMPDIR; export SLIC_SCRATCH=$TMPDIR
PYTHONNOUSERSITE=1 PYTHONPATH=$R9/harness_rs1:$R9/impl_rev16 $DOPT_PYTHON -W ignore $R9/rev16_build/code/rs16_t1s.py $1 $2 $3; rc=$?
rm -rf $TMPDIR; exit $rc

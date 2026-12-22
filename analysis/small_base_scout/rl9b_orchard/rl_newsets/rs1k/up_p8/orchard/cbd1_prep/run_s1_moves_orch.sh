#!/bin/bash
# CBD1_S1_MOVES on Orchard (CPU, via srun --overlap in chain job 191888): reads cbd1_s1/s1/roots, writes cbd1_s1_moves/out.
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; I=$R9/impl_mfr1; M=$R9/cbd1_s1_moves; K=$R9
SOLV=$W/dopt/solvers
export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
export DOPT_PY=${DOPT_PY:-$SOLV/bin/python_pinned} DOPT_CODE=$H OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export DOPT_T4D1_KIT=$K/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$K/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
mkdir -p $M/out
PYTHONNOUSERSITE=1 PYTHONPATH=$K/t4d1_prep/site:$K/t4d1_prep/kit:$H:$I $DOPT_PY $M/s1_moves.py $R9/cbd1_s1/s1/roots \
  $I/configs/q_table_fcr1.json $M/out/moves_orch.json

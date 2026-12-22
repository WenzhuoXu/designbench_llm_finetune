#!/bin/bash
# CBD1_S1_MOVES on drc (CPU, seconds): reads /storage/wxu/cbd1/s1/roots, writes /storage/wxu/cbd1/moves/moves_drc.json.
D=/storage/wxu/cbd1; K=$D/kits; I=$D/impl; H=/home/wxu/dopt_9b/pkb1/harness_rs1; M=$D/moves
SOLV=/storage/wxu/dopt/solvers
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh
export DOPT_PY=${DOPT_PY:-$SOLV/bin/python_pinned} DOPT_CODE=$H OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export DOPT_T4D1_KIT=$K/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$K/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
PYTHONNOUSERSITE=1 PYTHONPATH=$K/t4d1_prep/site:$K/t4d1_prep/kit:$H:$I nice -n 10 $DOPT_PY $M/s1_moves.py $D/s1/roots \
  $I/configs/q_table_fcr1.json $M/moves_drc.json

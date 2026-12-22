#!/bin/bash
# run s13c_prep.py on a CPU slice of the chain job (srun --overlap); bundle python with harness_rs1 + impl_mfr1 + cbd1_build.
# usage: run_s13c_prep.sh OUT_DIR [N_DRC_MAX]
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; I=$R9/impl_mfr1; B=$R9/cbd1_build; G=$R9/sgo1_build
SOLV=$W/dopt/solvers
export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
export DOPT_PY=${DOPT_PY:-$SOLV/bin/python_pinned}
export DOPT_CODE=$H PYTHONPATH=$H:$I:$B:$G PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
O=$G/s13c_tmp; mkdir -p $O/agf
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$O/agf
export DOPT_T1P_CACHE=$O/op1p DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json DOPT_LS_STABLE=$I/configs/s_table_imp1.json
exec $DOPT_PY $G/s13c_prep.py "$@"

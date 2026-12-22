#!/bin/bash
# cbd1 build: run one CPU script of cbd1_build under the oracle environment of stage 98v2 (bundle python, harness_rs1,
# impl_mfr1, the cbd1_s1 code dir for beam_collect). Called through srun --overlap in the chain job; caches of its own.
# usage: run_cpu_orch.sh SCRIPT.py ARGS...
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; I=$R9/impl_mfr1; CB=$R9/cbd1_build; C=$R9/cbd1_s1/code
SOLV=$W/dopt/solvers; O=$CB/cpu
mkdir -p $O/cache/fin_t4 $O/cache/fin_t3 $O/cache/op1p $O/tmp/agf
export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
export DOPT_PY=${DOPT_PY:-$SOLV/bin/python_pinned} DOPT_CODE=$H OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$O/tmp/agf
export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
export DOPT_T4D1_FIN_CACHE=${DOPT_T4D1_FIN_CACHE:-$O/cache/fin_t4} DOPT_PKB1_T3_KIT=$R9/pkb1_prep/kit_t3
export DOPT_PKB1_T3_FIN_CACHE=${DOPT_PKB1_T3_FIN_CACHE:-$O/cache/fin_t3}
export DOPT_T1P_CACHE=${DOPT_T1P_CACHE:-$O/cache/op1p} DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json
export DOPT_LS_STABLE=$I/configs/s_table_imp1.json
cd $CB
PYTHONNOUSERSITE=1 PYTHONPATH=$R9/t4d1_prep/site:$R9/t4d1_prep/kit:$H:$I:$CB:$C exec $DOPT_PY "$@"

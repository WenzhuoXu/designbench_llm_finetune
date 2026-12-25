#!/bin/bash
# rs16_env.sh SCRIPT ARGS...: a stage-16 pool script under the solver bundle's python with impl_gpk1h's value code (the installed cell
# valuer, as mpr1_build/code/env.sh) and rev16's own caches (rev16_build/cache, seeded from mpr1_build/cache).
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; I=$R9/impl_gpk1h; SOLV=$W/dopt/solvers; M=$R9/mpr1_build; RB=$R9/rev16_build     # (not B: env.sh sets B)
export DOPT_CODE=$H; source $SOLV/env.sh >&2; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh >&2
export PYTHONPATH=$H:$I:$M/code PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DOPT_SGO_BC_DIR=$R9/cbd1_s1/code DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site
export DOPT_T4D1_FIN_PYTHON=$SOLV/bin/python_pinned DOPT_T4D1_FIN_CACHE=$RB/cache/fin_t4
export DOPT_T1P_CACHE=$RB/cache/op1p DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json DOPT_LS_STABLE=$I/configs/s_table_imp1.json
export DOPT_EXR1_STABLE=$I/configs/s_table_exr1.json DOPT_LS_SLOTS=${DOPT_LS_SLOTS:-48}
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/rs16_agf_$$ MPR1_TOK=$R9/merged_fcr1g17
mkdir -p $AGF_TMP $RB/cache/fin_t4 $RB/cache/op1p
nice -n 10 $SOLV/bin/python_pinned -W ignore "$@"; rc=$?
rm -rf $AGF_TMP; exit $rc

#!/bin/bash
# rs16_run_trace.sh: rs16_run.py on trace CPU. The solver bundle's own build host class (EPYC 7713, glibc 2.28): its python runs natively
# with env_pinned.sh's numpy / OpenBLAS settings.
D=/trace/scratch/biosimmlab/wxu2/dopt/rs16; SOLV=/trace/scratch/biosimmlab/wxu2/dopt/bundle/test_v1; C=$D/code
grep -q "EPYC 7713" /proc/cpuinfo || { echo "ABORT: not an EPYC 7713"; exit 3; }
export DOPT_CODE=$C/harness_rs1; source $SOLV/env.sh
export NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" OPENBLAS_CORETYPE=ZEN
export PYTHONPATH=$C/harness_rs1:$C/impl_gpk1h PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
export DOPT_SGO_BC_DIR=$C/cbd1_s1/code DOPT_T4D1_KIT=$C/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$C/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
export DOPT_T4D1_FIN_CACHE=$D/cache/fin_t4 DOPT_T1P_CACHE=$D/cache/op1p
export DOPT_T1P_QTABLE=$C/impl_gpk1h/configs/q_table_fcr1.json DOPT_LS_STABLE=$C/impl_gpk1h/configs/s_table_imp1.json DOPT_EXR1_STABLE=$C/impl_gpk1h/configs/s_table_exr1.json
export DOPT_AGFEAS=$C/lab27/t1c/stack/agfeas AGF_TMP=/tmp/rs16_agf_$$ DOPT_LS_SLOTS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p $AGF_TMP $D/cache/fin_t4 $D/cache/op1p
$DOPT_PY -W ignore $C/rs16_run.py $D/${N4:-need_t4.jsonl} $D/${N1:-need_t1.jsonl} $D/need_problems.json $D/cache ${SLURM_CPUS_PER_TASK:-8} $D/STOP; rc=$?
rm -rf $AGF_TMP; exit $rc

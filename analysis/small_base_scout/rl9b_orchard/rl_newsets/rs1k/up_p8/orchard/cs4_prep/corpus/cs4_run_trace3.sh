#!/bin/bash
# cs4_run_trace3.sh: cs4_run_trace2.sh without the comparison (job 803155_0 on 12-26: 96 of 96 stored runs reproduced on an EPYC 9474F).
D=/trace/scratch/biosimmlab/wxu2/dopt/rs16; SOLV=/trace/scratch/biosimmlab/wxu2/dopt/bundle/test_v1; C=$D/code; X=$D/cs4
grep -q "EPYC 9474F" /proc/cpuinfo || { echo "ABORT: not an EPYC 9474F"; exit 3; }
export DOPT_CODE=$C/harness_rs1; source $SOLV/env.sh
export NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" OPENBLAS_CORETYPE=ZEN
export PYTHONPATH=$C/harness_rs1:$C/impl_gpk1h PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
export DOPT_SGO_BC_DIR=$C/cbd1_s1/code DOPT_T4D1_KIT=$C/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$C/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
export DOPT_T1P_QTABLE=$C/impl_gpk1h/configs/q_table_fcr1.json DOPT_LS_STABLE=$C/impl_gpk1h/configs/s_table_imp1.json DOPT_EXR1_STABLE=$C/impl_gpk1h/configs/s_table_exr1.json
NW=${SLURM_CPUS_PER_TASK:-96}
export DOPT_AGFEAS=$C/lab27/t1c/stack/agfeas AGF_TMP=/tmp/cs4_agf_$$ DOPT_LS_SLOTS=$NW
mkdir -p $AGF_TMP; : > $AGF_TMP/none.jsonl
export DOPT_T4D1_FIN_CACHE=$X/cache/fin_t4 DOPT_T1P_CACHE=$X/cache/op1p
mkdir -p $X/cache/fin_t4 $X/cache/op1p
awk -v n=$JOBN -v i=$JOBI 'NR % n == i' $X/need_t1_cs4.jsonl > $AGF_TMP/list.jsonl
$DOPT_PY -W ignore $C/rs16_run2.py $AGF_TMP/none.jsonl $AGF_TMP/list.jsonl $AGF_TMP/noprob.json $X/cache $NW $X/STOP; rc=$?
rm -rf $AGF_TMP; exit $rc

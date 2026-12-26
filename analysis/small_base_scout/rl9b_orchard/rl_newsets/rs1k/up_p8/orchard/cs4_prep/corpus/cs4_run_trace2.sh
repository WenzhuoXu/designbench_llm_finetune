#!/bin/bash
# cs4_run_trace2.sh: cs4_run_trace.sh on trace's cpuonly nodes (EPYC 9474F). First 96 stored operator runs of 12-24 (EPYC 7713, rs16/cache/op1p) are made
# again here and compared field by field (all but the times); any difference ends the job. Then this job's share of need_t1_cs4.jsonl.
D=/trace/scratch/biosimmlab/wxu2/dopt/rs16; SOLV=/trace/scratch/biosimmlab/wxu2/dopt/bundle/test_v1; C=$D/code; X=$D/cs4
grep -m1 "model name" /proc/cpuinfo
export DOPT_CODE=$C/harness_rs1; source $SOLV/env.sh
export NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" OPENBLAS_CORETYPE=ZEN
export PYTHONPATH=$C/harness_rs1:$C/impl_gpk1h PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
export DOPT_SGO_BC_DIR=$C/cbd1_s1/code DOPT_T4D1_KIT=$C/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$C/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
export DOPT_T1P_QTABLE=$C/impl_gpk1h/configs/q_table_fcr1.json DOPT_LS_STABLE=$C/impl_gpk1h/configs/s_table_imp1.json DOPT_EXR1_STABLE=$C/impl_gpk1h/configs/s_table_exr1.json
NW=${SLURM_CPUS_PER_TASK:-96}
export DOPT_AGFEAS=$C/lab27/t1c/stack/agfeas AGF_TMP=/tmp/cs4_agf_$$ DOPT_LS_SLOTS=$NW
mkdir -p $AGF_TMP; : > $AGF_TMP/none.jsonl
K=$X/chk_$JOBI; mkdir -p $K/fin_t4 $K/op1p
awk -v n=8 -v i=$JOBI 'NR % n == i' $D/need_t1.jsonl | head -96 > $AGF_TMP/chk.jsonl
DOPT_T4D1_FIN_CACHE=$K/fin_t4 DOPT_T1P_CACHE=$K/op1p $DOPT_PY -W ignore $C/rs16_run2.py $AGF_TMP/none.jsonl $AGF_TMP/chk.jsonl $AGF_TMP/noprob.json $K $NW $X/STOP
$DOPT_PY - $K/op1p $D/cache/op1p <<'PY' || { echo "ABORT: stored runs are not reproduced here"; rm -rf $AGF_TMP; exit 4; }
import glob, json, os, sys
a, b = sys.argv[1:3]
n = bad = 0
for p in glob.glob(a + "/*/*.json"):
    x, y = (json.load(open(q)) for q in (p, os.path.join(b, os.path.relpath(p, a))))
    n += 1
    d = [k for k in y if k in ("start_obj", "start_feasible", "best_obj", "best_design", "calls", "params", "path") and x.get(k) != y[k]]
    if d:
        bad += 1
        print("DIFF", p, {k: (x.get(k), y[k]) for k in d if k != "best_design"}, flush=True)
print("reproduced", n - bad, "of", n, flush=True)
sys.exit(bad > 0 or n < 90)
PY
export DOPT_T4D1_FIN_CACHE=$X/cache/fin_t4 DOPT_T1P_CACHE=$X/cache/op1p
mkdir -p $X/cache/fin_t4 $X/cache/op1p
awk -v n=$JOBN -v i=$JOBI 'NR % n == i' $X/need_t1_cs4.jsonl > $AGF_TMP/list.jsonl
$DOPT_PY -W ignore $C/rs16_run2.py $AGF_TMP/none.jsonl $AGF_TMP/list.jsonl $AGF_TMP/noprob.json $X/cache $NW $X/STOP; rc=$?
rm -rf $AGF_TMP; exit $rc

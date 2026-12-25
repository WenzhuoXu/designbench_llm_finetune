#!/bin/bash
TR=/trace/scratch/biosimmlab/wxu2/dopt
export PYTHONPATH=$TR/rs16/code/harness_rs1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp/t1l_$$; mkdir -p $TMPDIR
export DOPT_PYTHON=/trace/home/wxu2/dopt/envs/dopt/bin/python DOPT_LOADBENCH_TB=$TR/data/loadbench_tb
$DOPT_PYTHON -W ignore $TR/rs16/t1l/t1l_admit.py ${2:-$TR/inv/lb_release} ${3:-$TR/rs16/t1l/adm} ${1:-64}; rc=$?
rm -rf $TMPDIR; exit $rc

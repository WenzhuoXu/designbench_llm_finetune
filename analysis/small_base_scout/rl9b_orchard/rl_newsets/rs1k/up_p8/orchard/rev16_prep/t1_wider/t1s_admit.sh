#!/bin/bash
TR=/trace/scratch/biosimmlab/wxu2/dopt
export PYTHONPATH=$TR/rs16/code/harness_rs1:$TR/rs16/t1s/impl PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp/t1s_$$; mkdir -p $TMPDIR; export SLIC_SCRATCH=$TMPDIR
/trace/home/wxu2/dopt/envs/dopt/bin/python -W ignore $TR/rs16/t1s/${2:-t1s_admit.py} $TR/data/records/T1_filled_slic_sweep6k.jsonl.gz $TR/rs16/t1s/adm ${1:-24}; rc=$?
rm -rf $TMPDIR; exit $rc

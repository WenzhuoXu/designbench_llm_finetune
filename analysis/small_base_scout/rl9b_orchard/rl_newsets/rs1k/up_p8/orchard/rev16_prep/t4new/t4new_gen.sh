#!/bin/bash
# T4 board generation on trace CPU: t4new_gen.sh FIRST LAST
W=/trace/scratch/biosimmlab/wxu2/dopt; T=$W/t4new
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W/t4r2/harness_v42:$W/t4r2
export WORKERS=${SLURM_CPUS_PER_TASK:-8}
date; hostname
$W/envs/harness/bin/python $T/t4new_gen.py $T/gen $1 $2
date

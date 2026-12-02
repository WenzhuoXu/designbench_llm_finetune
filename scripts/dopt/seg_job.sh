#!/bin/bash
#SBATCH -p general
#SBATCH -A ccm
#SBATCH --qos=general_qos
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
# W1: LOADBench by segmented download, then fetch_sources.py records it (files present -> checksums, _files.tsv,
# _source.json). The allocation then stays open for the record builds (srun --overlap) until ROOT/data/logs/STOP_W1
# exists or the time limit.
set -uo pipefail
ROOT=/project/community/wxu2/dopt
echo "=== $(date -Is) host $(hostname) job ${SLURM_JOB_ID:-none}"
python3 $ROOT/repo/w1/seg_fetch.py --rec 21759759 --dir $ROOT/data/raw/loadbench --workers ${WORKERS:-24}
python3 $ROOT/repo/fetch_sources.py --root $ROOT --threads 4 loadbench
echo "=== $(date -Is) downloads finished; holding the allocation for builds"
while [ ! -f $ROOT/data/logs/STOP_W1 ]; do sleep 60; done
echo "=== $(date -Is) STOP_W1 seen, exiting"

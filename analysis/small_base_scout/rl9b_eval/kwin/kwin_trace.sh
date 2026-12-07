#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -J dopt_kwin
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/b1/logs/kwin_%j.out
# coordinator 12-07 17:40: per-call reward / q series of the 200 9B train-pool episodes (cs3 merged, seed 0), CPU only
set -euo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
K=$S/b1/kwin
P=$S/b1/pool_r3h_9b
export PYTHONPATH=$S/repo_scout
python3 $K/kwin.py extract --set "train=9B=$P/episodes/*__cs3_qwen35_9b_merged__s0.jsonl" \
  --problems $S/data/families/v4/T1/train.jsonl --problems $S/data/families/v4/T2/train.jsonl \
  --problems $S/data/families/v4/T3/train.jsonl --problems $S/data/families/v4/T4/train.jsonl \
  --units T1=163.59477120000003,T2=91.27993044406315,T3=1638.1449011689042,T4=9.254956199999999 \
  --out $K/series_train.jsonl
wc -l $K/series_train.jsonl

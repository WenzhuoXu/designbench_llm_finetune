#!/bin/bash
#SBATCH -p general
#SBATCH --qos=general_qos
#SBATCH -A ccm
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -J dopt9b_trainpool_1gpu
#SBATCH -o /project/community/wxu2/dopt_b1_9b/logs/trainpool_1gpu_%j.out
# 9B train-pool episodes on ONE H100 in Orchard's general partition (owner 12-06 ~02:00 via the coordinator; owner 02:20:
# submit only when it can start working: merged_run3 exists, round 3 has ended, and no other job of the owner's is
# running or pending in general). Same script, settings and episode dir as the chain stage 45 (four H100s), which
# takes over at the switch: it touches $OUT/STOP, this run stops at its next poll (<= 30 s, decisions checkpointed),
# and stage 45 resumes the same episodes in place.
#   One TP1 vLLM server on the allocated GPU: max-num-seqs 64 (KV at 0.90 of 80 GB ~ 1.5 M tokens ~ 60 sequences at
#   ~23k); client concurrency 64 (the server queues what the KV cannot hold).
#   All 200 finished -> verify + score -> DONE -> Drive relay to orchard/project/dopt_b1_9b/trainpool, where trace's
#   watcher (build_pool_9b_watch.sh) starts the pool build.
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b
[ -s $R9/merged_run3/MERGE.json ] || { echo "ABORT: $R9/merged_run3/MERGE.json missing"; exit 2; }
export MODEL=$R9/merged_run3 OUT=$R9/trainpool REL=orchard/project/dopt_b1_9b/trainpool CONC=${CONC:-64} MAX_SEQS=${MAX_SEQS:-64}
exec bash $R9/scripts/trainpool_9b_orchard.sh

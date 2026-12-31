#!/bin/bash
# Review 12-29, Tasks 9.5 / 10.11 / 10.18 / 10.20 R1, final tables: waits for the reading chain's tables after base 27B, then
# runs t1020.sh (tag final), t95.py (paired tables, both q scales) and nc27.py (natural-close shares). CPU, nice 19.
# usage (detached): bash final95.sh
set -uo pipefail
D=/storage/wxu/done_c2; C=$D/code; J=$D/rev1229/job4; O=$D/rev1229/r10/r1_final; F=$D/rev1229/r10/t95_final
E=$J/meas_base27b/runs/episodes_T4/base_qwen38
[ -e $F ] && { echo "ABORT $F exists"; exit 1; }
mkdir -p $F
log() { echo "$(date '+%F %T') [final95] $*" | tee -a $F/LOG.txt; }
log "waiting for $J/tables/read_after_base27b.md"
until [ -s $J/tables/read_after_base27b.md ] && grep -q "tables after base27b" $J/READ_LOG.txt; do sleep 60; done
n=$(ls $E | grep -c '__s[012]\.jsonl$')
[ $n -eq 72 ] || { log "ABORT base27b has $n finished episodes, expected 72"; exit 2; }
bash $C/r10/t1020.sh final || { log "ABORT t1020"; exit 3; }
python3 -I $C/r10/t95.py $O/tables.json $O/T4train24_score.jsonl $J/tables/read_after_base27b.json $F/pairs || { log "ABORT t95"; exit 4; }
python3 -I $C/r9/nc27.py $E 72 > $F/nc27.txt 2>&1 || { log "ABORT nc27"; exit 5; }
log "DONE $F"

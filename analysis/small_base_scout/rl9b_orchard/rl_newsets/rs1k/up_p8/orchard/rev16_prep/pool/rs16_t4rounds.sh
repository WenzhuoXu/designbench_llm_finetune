#!/bin/bash
# rs16_t4rounds.sh NW: after a copy of drc's run/ into rev16_build/t4new/run: reverse entries with values, then the records with labels
# (t4new/records_labelled.jsonl). Everything already in the caches or in the output is kept.
set -euo pipefail
B=/project/community/wxu2/dopt_b1_9b/rev16_build; NW=${1:-4}
bash $B/code/rs16_t4new.sh $NW
bash $B/code/rs16_env.sh $B/code/t4new_val.py $B/t4new $B/t4new/records_labelled.jsonl $NW

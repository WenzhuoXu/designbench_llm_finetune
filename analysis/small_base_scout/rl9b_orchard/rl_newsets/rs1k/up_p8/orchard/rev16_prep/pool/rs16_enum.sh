#!/bin/bash
# rs16_enum.sh: entries0.jsonl from pool_enum's own sources (run_inv.sh's list), then the finishes / operator runs their values miss.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; M=$R9/mpr1_build; X=$M/x; B=$R9/rev16_build; C=$B/code; A=$M/cache
if [ ! -e $B/cache/.seeded ]; then mkdir -p $B/cache; cp -r $M/cache/fin_t4 $M/cache/op1p $B/cache/; touch $B/cache/.seeded; fi
bash $C/rs16_env.sh $C/rs16_enum.py $M/code/pool_enum.py $M/enum2 $B/enum $R9/s15_inv/problems.json $R9/t4d1_prep/kit \
  "tree:s1=$R9/cbd1_s1/s1/roots@$A" "tree:drc_s1=$R9/gpk1_build/drc_s1/roots@$A" "tree:s2=$R9/cbd1_s2/s2/roots@$A" \
  "tree:s13=$R9/sgo1_coll/s13/roots@$A" "tree:drc_s13=$X/drc_s13/roots@$A" \
  "flash_t4:flash_t4=$M/flash_t4r2/rev2/*.jsonl" "flash_t1:flash_t1c=$X/flash_t1c/C/*.jsonl"
python3 $C/rs16_values.py split $B/enum $M/enum2
bash $C/rs16_env.sh $M/code/mpr1_req.py need $B/enum/value_in.jsonl $B/enum/need.jsonl ${NW:-4}
python3 $C/rs16_values.py need $B/enum

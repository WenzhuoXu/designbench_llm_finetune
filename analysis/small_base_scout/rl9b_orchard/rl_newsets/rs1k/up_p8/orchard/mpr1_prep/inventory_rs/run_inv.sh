#!/bin/bash
# run_inv.sh: the uncapped reverse-start inventory (rs_inventory.py) over pool_enum's own sources. CPU, stored files only.
W=/project/community/wxu2; R9=$W/dopt_b1_9b; M=$R9/mpr1_build; X=$M/x; V=$M/inv_rs
A=$M/cache
bash $V/env_inv.sh $M/code/pool_enum.py $R9/pool_mpr1/pool.jsonl $V/spans.json $V/out ${NW:-4} $R9/s15_inv/problems.json $R9/t4d1_prep/kit \
  "tree:s1=$R9/cbd1_s1/s1/roots@$A" "tree:drc_s1=$R9/gpk1_build/drc_s1/roots@$A" "tree:s2=$R9/cbd1_s2/s2/roots@$A" \
  "tree:s13=$R9/sgo1_coll/s13/roots@$A" "tree:drc_s13=$X/drc_s13/roots@$A" \
  "flash_t4:flash_t4=$M/flash_t4r2/rev2/*.jsonl" "flash_t1:flash_t1c=$X/flash_t1c/C/*.jsonl"

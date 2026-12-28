#!/bin/bash
# T3 finished pair on added seeds (coordinator 12-28): the stored criterion-2 finisher (fin_drc_ext.sh: leaders.py, then
# fin_c2_t3t4.py in /storage/wxu/dopt/fin_t3, then score_c2.py), unchanged, on the seed-LO..HI episodes of the added-seed
# run; the 30-episode input dirs hold copies of those episodes (fin_drc_ext.sh takes 30 per line and family).
# (paired_c2.py splits A-B at the first "-": table names carry no "-".)
# Then the per-line tables of seeds 0-2 (stored tables/T3_<line>.json) and LO..HI are joined and paired by paired_c2.py.
# usage: bash fin_t3_ext.sh 3 5        (CPU only)
set -euo pipefail
LO=${1:?}; HI=${2:?}; D=/storage/wxu/done_c2; X=$D/seeds_ext; S=s$LO$HI
declare -A SRC=([cs3]=$X/meas_cs3_T3/runs/sft/episodes_T3/cs3_qwen35_9b [fcr1g17]=$X/meas_fcr1g17_T3/runs/episodes_T3/fcr1_qwen35_9b_g17)
for L in cs3 fcr1g17; do
  E=$D/meas_${L}_$S/episodes_T3; mkdir -p $E
  for k in $(seq $LO $HI); do cp -p ${SRC[$L]}/*__s$k.jsonl $E/; done
  [ $(ls $E/*.jsonl | wc -l) -eq $(( 10 * (HI - LO + 1) )) ] || { echo "ABORT: $E count"; exit 3; }
done
for L in cs3 fcr1g17; do bash $D/code/fin_drc_ext.sh ${L}_$S T3; done
cd $D
python3 - $S $HI <<'PY'
import json, sys
S, HI = sys.argv[1:3]
for L in ("cs3", "fcr1g17"):
    a, b = json.load(open("tables/T3_%s.json" % L)), json.load(open("tables/T3_%s_%s.json" % (L, S)))
    assert not {(e["problem_id"], e["seed"]) for e in a["episodes"]} & {(e["problem_id"], e["seed"]) for e in b["episodes"]}
    json.dump({"summary": {"joined": ["tables/T3_%s.json" % L, "tables/T3_%s_%s.json" % (L, S)]},
               "episodes": a["episodes"] + b["episodes"]}, open("seeds_ext/tables/T3_%s_s0to%s.json" % (L, HI), "w"), indent=1)
PY
python3 code/paired_c2.py data/T3.jsonl seeds_ext/tables/paired_T3_fin_s0-$HI.json \
  "fcr1g17-cs3=seeds_ext/tables/T3_fcr1g17_s0to$HI.json-seeds_ext/tables/T3_cs3_s0to$HI.json" \
  > seeds_ext/tables/paired_T3_fin_s0-$HI.out 2>&1
python3 code/paired_c2.py data/T3.jsonl seeds_ext/tables/paired_T3_fin_s$LO-$HI.json \
  "fcr1g17-cs3=tables/T3_fcr1g17_$S.json-tables/T3_cs3_$S.json" > seeds_ext/tables/paired_T3_fin_s$LO-$HI.out 2>&1
cat seeds_ext/tables/paired_T3_fin_s0-$HI.out seeds_ext/tables/paired_T3_fin_s$LO-$HI.out

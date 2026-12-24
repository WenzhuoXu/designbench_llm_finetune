#!/bin/bash
# rs16_t4new.sh NW: reverse entries of the new T4 boards. In: rev16_build/t4new/run/{rounds.json, ep/*.jsonl} (copied from drc). Boards of
# complete rounds only. rs16_enum.py's flash_t4 reader takes every own design that opens a feasible class or raises the raw incumbent as a
# target (REV16_ORDER.md, T4 board pool), k <= 4; values by the installed cell valuer (mpr1_env.py value; it makes the finishes it misses,
# into rev16_build/cache). Out: rev16_build/enum_t4new/{entries0,value_in,value_out}.jsonl. A rerun after more rounds redoes it from the caches.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; M=$R9/mpr1_build; B=$R9/rev16_build; C=$B/code; T=$B/t4new; E=$B/enum_t4new; NW=${1:-4}
rm -rf $T/sel; mkdir -p $T/sel/rev2 $E
python3 - $T $E <<'PY'
import json, os, sys
t, e = sys.argv[1:]
b = [x for r in json.load(open(t + "/run/rounds.json"))["boards"] for x in r]
for x in b:
    os.symlink(f"{t}/run/ep/{x}.jsonl", f"{t}/sel/rev2/{x}.jsonl")
open(t + "/sel/facts.jsonl", "w").close()                          # the episodes were solved on the current solver
json.dump({"t4new|T4": b}, open(e + "/problems.json", "w"))
print("boards of complete rounds:", len(b))
PY
bash $C/rs16_env.sh $C/rs16_enum.py $M/code/pool_enum.py $M/enum2 $E $E/problems.json $R9/t4d1_prep/kit "flash_t4:t4new=$T/sel/rev2/*.jsonl"
python3 $C/rs16_values.py split $E $M/enum2
rm -f $E/value_out.jsonl.old; [ ! -e $E/value_out.jsonl ] || mv $E/value_out.jsonl $E/value_out.jsonl.old
bash $C/rs16_env.sh $M/code/mpr1_env.py value $E/value_in.jsonl $E/value_out.jsonl $NW
rm -f $E/value_out.jsonl.old
wc -l $E/entries0.jsonl $E/value_out.jsonl

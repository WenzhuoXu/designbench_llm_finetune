#!/bin/bash
# lab27 round 5: r5_pool.py = r5_pool_head.txt + the build part of dopt_b1_9b/impl/dopt_rl/pool.py (md5 da6a4803; as
# make_pool_r4.sh: from "from __future__ import annotations" to the "    return report" that ends build(), without the
# two torch import lines) with ONE line changed (the replay check keeps an episode whose only episode-level finding is
# "finished episode without a score"; see the head) + r5_pool_tail.txt (main: the build's own s_P, no reference pool).
set -euo pipefail
R5=/project/community/wxu2/dopt_b1_9b/lab27/r5; SRC=/project/community/wxu2/dopt_b1_9b/impl/dopt_rl/pool.py
[ "$(md5sum < $SRC | cut -c1-8)" = da6a4803 ] || { echo "ABORT: $SRC is not pool.py da6a4803"; exit 2; }
a=$(grep -n '^from __future__ import annotations$' $SRC | head -1 | cut -d: -f1)
b0=$(grep -n '^def build(' $SRC | head -1 | cut -d: -f1)
b=$(awk -v s=$b0 'NR > s && $0 == "    return report" {print NR; exit}' $SRC)
t1=$(grep -n '^import torch$' $SRC | cut -d: -f1); t2=$(grep -n '^from torch.utils.data import Dataset$' $SRC | cut -d: -f1)
echo "pool.py: copy lines $a-$b (build() from line $b0), drop lines $t1 and $t2"
[ -n "$a" ] && [ -n "$b" ] && [ -n "$t1" ] && [ -n "$t2" ] && [ $a -lt $t1 ] && [ $t2 -lt $b0 ] || { echo "ABORT: markers not found"; exit 2; }
OLD='                    and not str(e["what"]).startswith("score")'
NEW='                    and not str(e["what"]).startswith("score") and str(e["what"]) != "finished episode without a score"'
n=$(awk -v a=$a -v b=$b -v o="$OLD" 'NR >= a && NR <= b && $0 == o' $SRC | wc -l)
[ "$n" -eq 1 ] || { echo "ABORT: $n lines match the replay-check line"; exit 2; }
{ cat $R5/r5_pool_head.txt
  awk -v a=$a -v b=$b -v t1=$t1 -v t2=$t2 -v o="$OLD" -v nw="$NEW" 'NR >= a && NR <= b && NR != t1 && NR != t2 { print ($0 == o ? nw : $0) }' $SRC
  cat $R5/r5_pool_tail.txt; } > $R5/r5_pool.py.tmp
grep -c 'finished episode without a score' $R5/r5_pool.py.tmp
n=$(grep -c 'torch' $R5/r5_pool.py.tmp || true); echo "lines naming torch: $n (docstrings and comments only)"; grep -n torch $R5/r5_pool.py.tmp || true
mv $R5/r5_pool.py.tmp $R5/r5_pool.py
wc -l $R5/r5_pool.py

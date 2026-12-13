#!/bin/bash
# lab27 round 4: r4_pool.py = r4_pool_head.txt + the build part of dopt_b1_9b/impl/dopt_rl/pool.py (md5 da6a4803): from
# its line "from __future__ import annotations" to the "    return report" that ends build(), without the two lines
# "import torch" and "from torch.utils.data import Dataset" + r4_pool_tail.txt (main with the s_P from pool_r3h_9b).
set -euo pipefail
R4=/project/community/wxu2/dopt_b1_9b/lab27/r4; SRC=/project/community/wxu2/dopt_b1_9b/impl/dopt_rl/pool.py
[ "$(md5sum < $SRC | cut -c1-8)" = da6a4803 ] || { echo "ABORT: $SRC is not pool.py da6a4803"; exit 2; }
a=$(grep -n '^from __future__ import annotations$' $SRC | head -1 | cut -d: -f1)
b0=$(grep -n '^def build(' $SRC | head -1 | cut -d: -f1)
b=$(awk -v s=$b0 'NR > s && $0 == "    return report" {print NR; exit}' $SRC)
t1=$(grep -n '^import torch$' $SRC | cut -d: -f1); t2=$(grep -n '^from torch.utils.data import Dataset$' $SRC | cut -d: -f1)
echo "pool.py: copy lines $a-$b (build() from line $b0), drop lines $t1 and $t2"
[ -n "$a" ] && [ -n "$b" ] && [ -n "$t1" ] && [ -n "$t2" ] && [ $a -lt $t1 ] && [ $t2 -lt $b0 ] || { echo "ABORT: markers not found"; exit 2; }
{ cat $R4/r4_pool_head.txt; awk -v a=$a -v b=$b -v t1=$t1 -v t2=$t2 'NR >= a && NR <= b && NR != t1 && NR != t2' $SRC; cat $R4/r4_pool_tail.txt; } > $R4/r4_pool.py.tmp
n=$(grep -c 'torch' $R4/r4_pool.py.tmp || true); echo "lines naming torch: $n (docstrings and comments only)"; grep -n torch $R4/r4_pool.py.tmp || true
mv $R4/r4_pool.py.tmp $R4/r4_pool.py
wc -l $R4/r4_pool.py

#!/bin/bash
# T1pub collection score on drc (CPU, no solver): lab27_score.py (/storage/wxu/lab27, unchanged) on the first N states of the
# draw order (block 1: N = 21) with s_P = 2|better - ordinary| from the 09:42 train file (t1c_yield.py prep), units from
# coll/run; then the both-rule yield per circuit and phase against the no-difference expectation (t1c_yield.py yield).
#   bash t1c_score.sh OUT_NAME N
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
O=$C/$1; N=$2; PF=$T/data/ord_0942/train.jsonl
[ "$(md5sum < $PF | cut -c1-8)" = 09e6aa46 ] || { echo "ABORT: $PF md5"; exit 2; }
mkdir -p $O
$HPY $C/t1c_yield.py prep $C/states_t1pub.jsonl $PF $N $O/states_score.jsonl | tee $O/prep.out
PYTHONPATH=$H:/storage/wxu/lab27 $HPY /storage/wxu/lab27/lab27_score.py --states $O/states_score.jsonl --pool $C/pool \
  --runs $C/run --tokenizer $M9 --out $O --workers 6 > $O/score.log 2>&1 || { echo "ABORT: lab27_score.py ($(tail -2 $O/score.log))"; exit 3; }
$HPY $C/t1c_yield.py yield $O/states_score.jsonl $O/states_scored.jsonl | tee $O/yield.md
echo "=== $(date '+%F %T') [t1c score] $1: $(wc -l < $O/states_scored.jsonl) of $N states scored; $(tail -1 $O/yield.md)" >> $C/LOG.txt

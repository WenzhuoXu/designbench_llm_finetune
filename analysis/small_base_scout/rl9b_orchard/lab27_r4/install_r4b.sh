#!/bin/bash
# lab27 round 4, install of phases B and C for stage 78 (12-12 evening): new files only; PHASES_READY last.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; R4=$L/r4; U=$L/r4_upload
cd $U && sed -i 's/\r$//' *.sh *.py *.txt
cp r4_pool_head.txt r4_pool_tail.txt make_pool_r4.sh lab27_draw_r4.py r4_states.sh make_chain_r4.sh install_r4b.sh $R4/
bash $R4/make_pool_r4.sh
bash $R4/make_chain_r4.sh
bash -n $R4/r4_states.sh
source $W/dopt/solvers/env.sh >/dev/null 2>&1; source $W/dopt/solvers/env_pinned.sh >/dev/null 2>&1
cd $R9/harness
PYTHONPATH=$R9/harness:$R9/impl $DOPT_PY -c "
import importlib.util, sys
s = importlib.util.spec_from_file_location('r4_pool', '$R4/r4_pool.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
assert 'torch' not in sys.modules, 'torch imported'
print('r4_pool imports ok; build', m.build.__code__.co_argcount, 'args')" 2>&1 | grep -v 'PyTorch was not found'
# the draw's code path on round 3's pool (seed-0 cs3 logs), output to /tmp only
$DOPT_PY $R4/lab27_draw_r4.py $R9/pool_r3h_9b none /tmp/r4_draw_check.jsonl 8 /dev/null 1970 24 T4 370 '__s0\.jsonl$' > /tmp/r4_draw_check.json
python3 -c "import json; d=json.load(open('/tmp/r4_draw_check.json')); print('draw check on pool_r3h_9b:', d['states'], 'of', d['states_before_cut'], 'rounds', d['pick_rounds_in_file'][0], '-', d['pick_rounds_in_file'][-1], 'problems', d['problems'])"
head -c 300 /tmp/r4_draw_check.jsonl; echo; rm -f /tmp/r4_draw_check.jsonl /tmp/r4_draw_check.json
(cd $R4 && md5sum r4_states.sh r4_pool.py lab27_draw_r4.py r4_merge.sh ../lab27_chain_r4.sh > .MD5SUMS_r4.new && mv .MD5SUMS_r4.new MD5SUMS_r4 && md5sum -c --quiet MD5SUMS_r4 && echo r4_md5ok)
touch $R4/PHASES_READY
echo "PHASES_READY $(date '+%F %T')"; cat $R4/MD5SUMS_r4

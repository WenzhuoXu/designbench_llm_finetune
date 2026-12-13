#!/bin/bash
# coordinator 12-13 10:1x item 3: dopt.rescore of j3522 (cs3) and j3540 (step 4) on the nine problems common to the
# prelim and final T4 v4.2 held-out files, against the final file (stdeval labels 'final'); the paired step4 - cs3
# table with the before / after-feasibility split (t4pair3.py, as tables_s4.sh). CPU only, stored episodes.
set -uo pipefail
T=/home/wxu/dopt_9b/t4r2; C=$T/code_fin; O=$T/fin9; PF=/storage/wxu/dopt/t4rev/v42_final/heldout.jsonl
source /storage/wxu/dopt/solvers/env.sh; source /storage/wxu/dopt/solvers/env_pinned.sh
export DOPT_CODE=$T/repo PYTHONPATH=$T/repo:$C PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
mkdir -p $O/ep/cs3 $O/ep/s4
echo "final heldout $(md5sum < $PF | cut -c1-8)"
P9=$($DOPT_PY -c "
import json
f = [json.loads(l)['problem_id'] for l in open('$PF') if l.strip()]
p = [json.loads(l)['problem_id'] for l in open('$T/data/heldout_prelim.jsonl') if l.strip()]
print(' '.join(sorted(set(f) & set(p))))")
echo "common: $(echo $P9 | wc -w) problems: $P9"
for a in cs3:meas_cs3/runs/sft/episodes_T4/cs3_qwen35_9b s4:meas_s4/runs/sft/episodes_T4/lab27s4_qwen35_9b; do
  n=${a%%:*}; d=$T/${a#*:}
  for p in $P9; do for k in 0 1 2; do ln -f $d/${p}__s$k.jsonl $O/ep/$n/; done; done
  echo "$n: $(ls $O/ep/$n | wc -l) episodes linked"
done
$DOPT_PY -m dopt.rescore score --episodes $O/ep/cs3 --episodes $O/ep/s4 --problems $PF \
  --pair lab27s4_qwen35_9b:cs3_qwen35_9b --out $O/rescore_fin9 > $O/rescore_fin9.log 2>&1; echo "rescore rc=$?"
$DOPT_PY $C/t4pair3.py --ref "$O/ep/cs3/*__s{k}.jsonl" --arm "lab27s4=$O/ep/s4/*__s{k}.jsonl" --problems $PF \
  --drop T4_board_0044 --out $O/t4pair_lab27s4_vs_cs3_fin9; echo "t4pair3 rc=$?"

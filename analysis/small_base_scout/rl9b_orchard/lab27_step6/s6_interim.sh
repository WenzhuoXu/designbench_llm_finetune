#!/bin/bash
# lab27 step 6, interim T1pub score + rows on the states complete so far (information for the install report; stage 85 scores
# and builds again on all 375 states). Same commands as lab27s6_train.sh steps 1-2, on the states whose five units all have a
# done marker and C file (run + run_drc), into lab27/step6/interim_<time>. Run on the chain job's node (srun --overlap).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S5=$L/step5; S6=$L/step6; X=$L/t1c
B=$W/dopt/solvers; M9=$R9/merged_run3; H=$X/harness_t1c; KPY=$W/envs/kshot/bin/python
O=$S6/interim_$(date +%H%M); mkdir -p $O
export HF_HOME=$W/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export DOPT_CODE=$H; source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$L:$S6 DOPT_AGFEAS=$X/stack/agfeas AGF_TMP=/tmp/lab27s6_int_agf OMP_NUM_THREADS=1
mkdir -p $AGF_TMP
$DOPT_PY $S6/t1c_yield.py prep $X/states_t1pub_v3.jsonl $X/data/train.jsonl 0 $O/states_all.jsonl > $O/prep.out
$KPY -I -c '
import json, os, sys
X, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
k = 0
with open(dst, "w") as f:
    for l in open(src):
        e = json.loads(l)
        ok = all(any(os.path.exists(os.path.join(X, r, "done", e["sid"] + "__" + u + ".json")) for r in ("run", "run_drc"))
                 and any(os.path.exists(os.path.join(X, r, "C", e["sid"] + "__" + u + ".jsonl")) for r in ("run", "run_drc"))
                 for u in ("g27_0", "g27_1", "cs3_1", "cs3_2", "cs3_3"))
        if ok:
            f.write(l); k += 1
print(k, "complete states")' $X $O/states_all.jsonl $O/states_score.jsonl | tee $O/complete.out
cd $H && $DOPT_PY $L/lab27_score.py --states $O/states_score.jsonl --pool $X/pool2 --runs $X/run,$X/run_drc \
  --tokenizer $M9 --out $O --workers 8 > $O/score.log 2>&1 || { echo "score failed: $(tail -2 $O/score.log)"; exit 3; }
$DOPT_PY $S6/t1c_yield.py yield $O/states_score.jsonl $O/states_scored.jsonl > $O/yield.md
$DOPT_PY $S6/build_rows_t1c.py --score $O --states $O/states_score.jsonl --out $O/rows --tokenizer $M9 \
  --other-rows $S5/work/rows/rows_s5.jsonl --p-rule held > $O/build_rows.log 2>&1 || { echo "rows failed: $(tail -2 $O/build_rows.log)"; exit 4; }
$DOPT_PY $S6/build_rows_t1c.py --score $O --states $O/states_score.jsonl --out $O/rows_incumbent --tokenizer $M9 \
  --other-rows $S5/work/rows/rows_s5.jsonl --p-rule incumbent > $O/build_rows_incumbent.log 2>&1
$KPY -I -c "
import json, sys
t5 = n5 = 0
for l in open(sys.argv[1]):
    x = json.loads(l); t5 += len(x['prompt_ids']) + len(x['completion_ids']); n5 += 1
r = json.load(open(sys.argv[2]))
print('T1pub rows %d (%.2fM tok) vs step-5 %d rows (%.2fM tok): share %.4f of rows, %.4f of tokens' % (r['rows'], r['tokens'] / 1e6, n5, t5 / 1e6,
      r['rows'] / (r['rows'] + n5), r['tokens'] / (r['tokens'] + t5)))" $S5/work/rows/rows_s5.jsonl $O/rows/report.json | tee $O/share.out
echo "OUT $O"

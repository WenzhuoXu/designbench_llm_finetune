#!/bin/bash
# Cold-start teacher pilot on T1-T4 (trace CPU, coordinator GO 12-02).
# Usage: bash slurm/dopt_pilot.sh STAGE [ARG]
#   calib SRC   select 10 problems/family (5 repair, 5 headroom) from SRC/{T1..T4}/problems.jsonl,
#               then the effort calibration: first 3 decisions of 4 problems/family at max, high, low
#   run EFFORT  40 teacher episodes at EFFORT + the comparators (3 seeds) on the same problems
#   finish      replay (teacher, comparators), rows (format v1), report, Drive backup (keep)
# Resumable: teacher episodes checkpoint after every decision; finished episodes are skipped.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
TOK=$S/hf/Qwen3.8-27B-tok
P=$S/runs/harness/pilot1
CAP=10
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
cd /trace/home/wxu2/dopt/repo/harness
mkdir -p $P
$PY -c 'import skfem' 2>/dev/null || $S/envs/harness/bin/pip install -q scikit-fem==12.0.2
STAGE=$1
echo "=== $(date -Is) $(hostname) stage $STAGE ${2:-}"
case $STAGE in
calib)
  SRC=$2
  [ -s $P/problems.jsonl ] || $PY -m dopt.pilot select --src $SRC --out $P/problems.jsonl || exit 3
  IDS=$($PY -c "
import json, collections
c = collections.defaultdict(list)
for l in open('$P/problems.jsonl'):
    r = json.loads(l)
    k = (r['family'], r['start'])
    if len(c[k]) < 2: c[k].append(r['problem_id'])
print(','.join(x for v in c.values() for x in v))")
  echo "calibration problems: $IDS"
  $PY -m dopt.pilot teacher --problems $P/problems.jsonl --problem-ids "$IDS" --out $P/effort \
      --effort max,high,low --max-new-calls 3 --workers 48 --cap $CAP --ledger $P/cost_ledger.tsv --tokenizer $TOK
  $PY -m dopt.pilot effort --dirs $P/effort --out $P/effort_report.json
  ;;
run)
  EFFORT=$2
  $PY -m dopt.pilot teacher --problems $P/problems.jsonl --out $P/teacher --effort $EFFORT \
      --workers 40 --cap $CAP --ledger $P/cost_ledger.tsv --tokenizer $TOK > $P/teacher.log 2>&1 &
  TPID=$!
  $PY -m dopt.cli run --problems $P/problems.jsonl --methods uniform,greedy,phi_select,evo,cmaes,nsga2,turbo \
      --seeds 3 --workers ${CMP_WORKERS:-18} --out $P/comparators > $P/comparators.log 2>&1
  echo "comparators exit $?"
  wait $TPID
  echo "teacher exit $?"
  tail -3 $P/teacher.log
  ;;
finish)
  $PY -m dopt.cli verify --episodes $P/teacher --problems $P/problems.jsonl --workers 8 --out $P/verify_teacher.json
  $PY -m dopt.cli verify --episodes $P/comparators --problems $P/problems.jsonl --workers 22 --out $P/verify_comparators.json
  $PY -m dopt.cli rows --episodes $P/teacher --problems $P/problems.jsonl --tokenizer $TOK --out $P/rows.jsonl
  $PY -m dopt.pilot report --pilot $P --out $P/report
  ~/bin/gbk.sh $P trace/scratch/dopt/runs/harness/pilot1 keep
  ;;
esac
echo "=== $(date -Is) done $STAGE"

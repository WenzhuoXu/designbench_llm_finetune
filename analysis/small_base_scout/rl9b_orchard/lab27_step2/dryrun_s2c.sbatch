#!/bin/bash
#SBATCH -J lab27s2c_dry
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH --exclude=orchard-community-4
#SBATCH -o /project/community/wxu2/dopt_b1_9b/lab27/step2/logs/dryrun_c_%j.out
# lab27 step 2, final composition (coordinator 12-12 GO: all of rows_r3 + screened T4 rows): dry run on round 1 (score_184828) + rows_r3 mix-in. CPU only, off the
# chain node. Output in step2/work/dry_r1b (counts kept; the row files are removed after the counts).
set -o pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S2=$L/step2; B=$W/dopt/solvers; M9=$R9/merged_run3
O=$S2/work/dry_r1c; SRC=$S2/work/src
mkdir -p $O
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') $(hostname) start"
[ "$(sha1sum < $SRC/rows_r3.jsonl | cut -c1-12)" = 5d176e3ce9b1 ] || { echo "rows_r3 sha1 mismatch"; exit 3; }
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$R9/harness PYTHONPATH=$R9/harness:$L
$DOPT_PY $S2/build_rows_s2.py --score $L/score_184828 --rows-r3 $SRC/rows_r3.jsonl --out $O --tokenizer $M9 \
  > $O/build.log 2>&1 || { echo "builder FAIL"; tail -30 $O/build.log; exit 1; }
cat $O/report.md
wc -l $O/rows_s2*.jsonl
sha1sum $O/rows_s2.jsonl $O/rows_s2_g27.jsonl $O/rows_s2_mix.jsonl > $O/SHA1SUMS; cat $O/SHA1SUMS
rm -f $O/rows_s2.jsonl $O/rows_s2_mix.jsonl
echo "$(date '+%F %T') DONE"

#!/bin/bash
#SBATCH -J lab27s2_dry
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH --exclude=orchard-community-4
#SBATCH -o /project/community/wxu2/dopt_b1_9b/lab27/step2/logs/dryrun_%j.out
# lab27 step 2 (coordinator 12-11 23:10, item 2): dry run of the row builder on round 1 (score_184828) + rows_r3 mix-in.
# CPU only, general partition, off the chain node. Outputs in $HOME/lab27s2/dry_r1 (project storage is full).
# Also: the trainer package (2db800e) imports in envs/kshot and resolves the 9B's declared class (no GPU, no weights).
set -o pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S2=$L/step2; B=$W/dopt/solvers; M9=$R9/merged_run3
O=$HOME/lab27s2/dry_r1; SRC=$HOME/lab27s2/src
mkdir -p $O $SRC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
echo "$(date '+%F %T') $(hostname) start"
if [ "$(sha1sum < $SRC/rows_r3.jsonl 2>/dev/null | cut -c1-12)" != 5d176e3ce9b1 ]; then
  rclone copy gdrive:dopt_backup/drc/home/dopt_9b/rows_r3/rows_r3.jsonl $SRC/ --transfers 4 -q || { echo "rclone failed"; exit 3; }
fi
S=$(sha1sum < $SRC/rows_r3.jsonl | cut -c1-12); echo "rows_r3.jsonl sha1 $S ($(wc -l < $SRC/rows_r3.jsonl) rows)"
[ "$S" = 5d176e3ce9b1 ] || { echo "rows_r3 sha1 mismatch"; exit 3; }
source $B/env.sh
echo "$(date '+%F %T') builder"
$DOPT_PY $S2/build_rows_s2.py --score $L/score_184828 --rows-r3 $SRC/rows_r3.jsonl --out $O --tokenizer $M9 \
  > $O/build.log 2>&1 || { echo "builder FAIL"; tail -30 $O/build.log; exit 1; }
cat $O/report.md
sha1sum $O/rows_s2.jsonl $O/rows_s2_g27.jsonl $O/rows_s2_mix.jsonl > $O/SHA1SUMS; cat $O/SHA1SUMS
wc -l $O/rows_s2*.jsonl
echo "$(date '+%F %T') trainer import check (envs/kshot, repo 2db800e)"
cd $S2 && PYTHONPATH=$S2/repo_2db800e timeout 900 $W/envs/kshot/bin/python -c "
import transformers, torch, peft, fla
print('transformers', transformers.__version__, 'torch', torch.__version__, 'peft', peft.__version__, 'fla', fla.__version__)
from llm_finetune.rl_dataxp import sft_rows, trainer
from llm_finetune.models.loader import _model_class
print('model class', _model_class('$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a', None, {'trust_remote_code': True}).__name__)
import importlib.util as u; print('causal_conv1d', bool(u.find_spec('causal_conv1d')))
" 2>&1 | grep -v Warning | tail -5
echo "$(date '+%F %T') DONE"

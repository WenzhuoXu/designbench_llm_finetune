#!/bin/bash
# A2 (coordinator 12-03 ~11:30, owner "那你用gpt跑一下呢"): openai/gpt-6.2-sol on the same 12 v4 T2 train
# problems (seed 0) as teacher selection, EVALUATION ONLY: its episodes are never rows or training data
# (actor kind teacher_eval, which rows.build skips; reasoning is not returned, reasoning.exclude).
# Settings as teacher selection: format v2, B 40, think budget 8,000 with up to 4 over-budget redraws, counted
# on the usage's reasoning_tokens (--eval-only), effort high, k_recent 3, max_tokens 32k, max_model_len from
# dopt.context (131072). Sampling: the endpoint's own (the OpenAI endpoint accepts neither temperature nor
# top_p, so both are omitted). No reasoning-text gate. Cap $12, whole episodes admitted (--admission); every
# call checks the key's total usage and stops new work at KEY_STOP $46 (hard total $49).
# Provider: openai (OpenRouter, the account's allowed endpoint), no fallback.
#   bash slurm/dopt_v4_teacher_select_gpt.sh     (resumable: finished episodes are skipped, partials resume)
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
TOK=$S/hf/Qwen3.8-27B-tok
V4=$S/data/families/v4
R=$S/runs/harness/v4
O=$R/teacher_select
SL=gpt62sol
IDS=T2_naca_0002,T2_naca_0021,T2_naca_0033,T2_naca_0040,T2_naca_0056,T2_naca_0058,T2_naca_0069,T2_naca_0076,T2_naca_0165,T2_naca_0211,T2_naca_0230,T2_naca_0248
KEY_STOP=${KEY_STOP:-46}
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp
cd /trace/home/wxu2/dopt/repo/harness
mkdir -p $O/logs $O/$SL $TMPDIR
log() { echo "=== $(date '+%F %T') $*"; }
[ -f dopt/FORMAT_V2 ] || { log "ABORT: checkout lacks dopt/FORMAT_V2"; exit 3; }
echo "evaluation only (coordinator 12-03 A2): never rows or training data" > $O/$SL/EVAL_ONLY

log "$SL: start openai/gpt-6.2-sol provider openai cap \$12 key stop \$$KEY_STOP on $(hostname)"
$PY -m dopt.pilot teacher --problems $V4/T2/train.jsonl --problem-ids $IDS --out $O/$SL --method teacher_$SL \
    --model openai/gpt-6.2-sol --provider openai --effort high --think-budget 8000 --k-recent 3 --workers 12 \
    --cap 12 --ledger $O/$SL/cost_ledger.tsv --tokenizer $TOK --key-stop $KEY_STOP --admission \
    --eval-only --sampling endpoint > $O/logs/$SL.log 2>&1
log "$SL: exit $? ($(grep -E 'admission_closed' $O/logs/$SL.log | tail -1 | cut -c1-300)) ($(grep -F spent_total $O/logs/$SL.log | tail -1 | cut -c1-200))"
$PY -m dopt.cli verify --episodes $O/$SL --problems $V4/T2/train.jsonl --workers 4 --out $O/verify_$SL.json \
    > $O/logs/$SL.verify.log 2>&1
log "$SL: verify $(head -c 200 $O/verify_$SL.json | tr -d '\n')"
$PY -m dopt.teacher_select report --runs $O --flash $R/teacher_T2 --base-scores $O/base_T2_scores.json \
    --base-eps $S/runs/v4_train_base/episodes/base_qwen38 --ids $IDS --out $O/report > $O/logs/report.log 2>&1
log "report: $O/report/teacher_select.md"
~/bin/gbk.sh $O trace/scratch/dopt/runs/harness/v4/teacher_select keep
log "done"

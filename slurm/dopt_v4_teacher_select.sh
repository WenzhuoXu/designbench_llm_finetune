#!/bin/bash
# Teacher selection on trace (coordinator order 12-03 09:50, owner "同时做"): four open-weight candidates on
# the 12 v4 T2 train problems (seed 0) where Flash and the base model have both finished. Settings as the
# Flash T2 bulk run: format v2, B 40, think budget 8,000 with up to 4 over-budget redraws, effort high
# (every chosen endpoint lists reasoning), T 1.0 / top-p 1.0, k_recent 3, max_tokens 32k, max_model_len
# from dopt.context. Per model: its own spend cap and ledger; a gate decision first (a model whose reply
# has no reasoning text stops there, NO_REASONING); episodes admitted only while the projected spend fits
# the cap; every call checks the key's total usage (/key) and stops at KEY_STOP (hard total $49).
# Providers: ordered lists, no fallback outside them; the account's data policy filters them (the
# first-party deepseek endpoint is blocked); fp8 or unquantised endpoints first, fp4 left out.
#   bash slurm/dopt_v4_teacher_select.sh        (resumable: finished episodes are skipped, partials resume)
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
TOK=$S/hf/Qwen3.8-27B-tok
V4=$S/data/families/v4
R=$S/runs/harness/v4
O=$R/teacher_select
IDS=T2_naca_0002,T2_naca_0021,T2_naca_0033,T2_naca_0040,T2_naca_0056,T2_naca_0058,T2_naca_0069,T2_naca_0076,T2_naca_0165,T2_naca_0211,T2_naca_0230,T2_naca_0248
KEY_STOP=${KEY_STOP:-46}
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp
cd /trace/home/wxu2/dopt/repo/harness
mkdir -p $O/logs $TMPDIR
log() { echo "=== $(date '+%F %T') $*"; }
[ -f dopt/FORMAT_V2 ] || { log "ABORT: checkout lacks dopt/FORMAT_V2"; exit 3; }

one() {   # slug model providers cap
  local SL=$1 M=$2 PV=$3 CAP=$4
  mkdir -p $O/$SL
  log "$SL: start $M providers $PV cap \$$CAP"
  $PY -m dopt.pilot teacher --problems $V4/T2/train.jsonl --problem-ids $IDS --out $O/$SL --method teacher_$SL \
      --model $M --provider "$PV" --effort high --think-budget 8000 --k-recent 3 --workers 12 --cap $CAP \
      --ledger $O/$SL/cost_ledger.tsv --tokenizer $TOK --key-stop $KEY_STOP --require-reasoning --admission \
      > $O/logs/$SL.log 2>&1
  log "$SL: exit $? ($(grep -E '"gate"|no_reasoning|admission_closed' $O/logs/$SL.log | tail -2 | tr '\n' ' ' | cut -c1-300)) ($(tail -1 $O/logs/$SL.log | cut -c1-200))"
  $PY -m dopt.cli verify --episodes $O/$SL --problems $V4/T2/train.jsonl --workers 4 --out $O/verify_$SL.json \
      > $O/logs/$SL.verify.log 2>&1
  log "$SL: verify $(head -c 200 $O/verify_$SL.json | tr -d '\n')"
}

log "teacher selection start on $(hostname); key stop \$$KEY_STOP; max_model_len $($PY -c 'from dopt.context import MAX_MODEL_LEN; print(MAX_MODEL_LEN)')"
one dsv4pro   deepseek/deepseek-v4-pro         "baidu/fp8,siliconflow/fp8,deepinfra/fp8,alibaba/fp8,azure/us" 6   &
one inkling   thinkingmachines/inkling         "together,together/us"                                         9   &
one inkling2s thinkingmachines/inkling-2-small "cloudflare,fireworks,together"                                2   &
one minimaxm3 minimax/minimax-m3               "deepinfra/fp8,parasail/fp8,minimax"                           3.5 &
wait
if [ -s $O/base_T2_scores.json ]; then
  $PY -m dopt.teacher_select report --runs $O --flash $R/teacher_T2 --base-scores $O/base_T2_scores.json \
      --ids $IDS --out $O/report > $O/logs/report.log 2>&1
  log "report: $O/report/teacher_select.md"
else
  log "report waits for $O/base_T2_scores.json (drc base footers)"
fi
~/bin/gbk.sh $O trace/scratch/dopt/runs/harness/v4/teacher_select keep
log "done"

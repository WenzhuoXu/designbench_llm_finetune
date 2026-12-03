#!/bin/bash
# A3 (coordinator 12-03 ~12:15; owner: OpenAI terms risk accepted, GPT outputs may become training data,
# small batch first, then review + Gemini check, then the full run). gpt-6.2-sol as teacher through the
# OpenAI Responses API directly (key ~/.openai_key, read inside the actor only), actor kind teacher:
#  1. the 12 A2 T2 episodes (teacher_select/gpt62sol, via OpenRouter's OpenAI endpoint) copied with actor kind
#     teacher to teacher_gpt/T2/ (content otherwise unchanged), then replay-verified;
#  2. small batch: 3 train problems per family for T1 T3 T4 (seed 0), taken from the 12 per family Orchard
#     stage 15 runs for base (problems_<F>.jsonl, so base is matched), different groups:
#       T1 1 repair + 2 headroom, T3 2 repair + 1 headroom, T4 1 repair + 2 headroom;
#     settings as A2: format v2, B 40, think budget 8,000 on usage reasoning_tokens with up to 4 over-budget
#     redraws, effort high, k_recent 3, max_output_tokens 32k, max_model_len 131072, no summary requested;
#     cost from OpenAI list prices; cap $20 with whole-episode admission priced per family;
#  3. replay verify, the per-family report (dopt.teacher_gpt), Drive relay (keep).
#   bash slurm/dopt_v4_teacher_gpt_batch1.sh      (resumable: finished episodes are skipped, partials resume)
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
TOK=$S/hf/Qwen3.8-27B-tok
V4=$S/data/families/v4
R=$S/runs/harness/v4
O=$R/teacher_gpt
B=$O/batch1
IDS=T1_ldo_folded_cascode_0086,T1_Ramos_PFC_Pin_3_0087,T1_Leung_NMCNR_Pin_3_0182,T3_cantilever_0199,T3_bridge_0257,T3_tower_0015,T4_board_0050,T4_board_0039,T4_board_0035
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp
cd /trace/home/wxu2/dopt/repo/harness
mkdir -p $O/logs $B $TMPDIR
log() { echo "=== $(date '+%F %T') $*"; }
[ -f dopt/FORMAT_V2 ] || { log "ABORT: checkout lacks dopt/FORMAT_V2"; exit 3; }

# 1. T2 copies as teacher data
if [ ! -s $O/verify_T2.json ]; then
  $PY -m dopt.teacher_gpt relabel --src $R/teacher_select/gpt62sol/teacher_gpt62sol --dst $O/T2/teacher_gpt62sol \
      > $O/logs/relabel_T2.log 2>&1
  log "T2 relabel: $(tail -1 $O/logs/relabel_T2.log | cut -c1-200)"
  $PY -m dopt.cli verify --episodes $O/T2 --problems $V4/T2/train.jsonl --workers 4 --out $O/verify_T2.json \
      > $O/logs/verify_T2.log 2>&1
  log "T2 verify: $(head -c 200 $O/verify_T2.json | tr -d '\n')"
fi

# 2. small batch
cat $V4/T1/train.jsonl $V4/T3/train.jsonl $V4/T4/train.jsonl > $B/problems_T1T3T4.jsonl
log "batch1: start gpt-6.2-sol (OpenAI direct) cap \$20 on $(hostname)"
$PY -m dopt.pilot teacher --api openai --key-file ~/.openai_key --model gpt-6.2-sol \
    --problems $B/problems_T1T3T4.jsonl --problem-ids $IDS --out $B --method teacher_gpt62sol \
    --effort high --think-budget 8000 --k-recent 3 --workers 9 --cap 20 --ledger $B/cost_ledger.tsv \
    --tokenizer $TOK --sampling endpoint --admission > $O/logs/batch1.log 2>&1
log "batch1: exit $? ($(grep -E 'admission_closed' $O/logs/batch1.log | tail -1 | cut -c1-300)) ($(grep -F spent_total $O/logs/batch1.log | tail -1 | cut -c1-200))"
$PY -m dopt.cli verify --episodes $B --problems $B/problems_T1T3T4.jsonl --workers 6 --out $O/verify_batch1.json \
    > $O/logs/verify_batch1.log 2>&1
log "batch1: verify $(head -c 200 $O/verify_batch1.json | tr -d '\n')"

# 3. report + Drive
$PY -m dopt.teacher_gpt report --runs $O --base-eps $S/runs/v4_train_base/episodes/base_qwen38 --out $O/report \
    > $O/logs/report.log 2>&1
log "report: $O/report/teacher_gpt.md"
~/bin/gbk.sh $O trace/scratch/dopt/runs/harness/v4/teacher_gpt keep
log "done"

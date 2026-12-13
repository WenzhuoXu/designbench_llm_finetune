#!/bin/bash
# lab27 step 5, stage 83 (coordinator 12-13 10:1x): cs3 on T4_board_0108 x seeds 0/1/2, so the paired table on the final T4
# v4.2 held-out file covers all ten problems (cs3's stored episodes, drc j3522, cover the other nine). harness_r5; j3522's
# client settings (drc t4r2/code/measure_t4r2.sh, eval_cs3_t4r2.sh): model sft9b_r3 = base Qwen3.5-9B + the cs3 LoRA
# adapters/run3/final served by vLLM, method cs3_qwen35_9b, format v2, B 40, think budget 8,000 (forced close), answer cap
# 1,024, max-model-len 131072, T 1.0, top-p .95, top-k 20, presence penalty 1.5, --no-token-ids, seeds 0-2 at once,
# concurrency 30. Solver check of the problem file first; replay verify and score after. Per-decision checkpoints: a rerun
# resumes; up to 3 client attempts.
#   URLS=http://h:p/v1 M=<out dir> PF=<problem file> ADAPTER=<run3/final> bash measure_cs3_0108.sh
set -uo pipefail
WO=/project/community/wxu2; H=$WO/dopt_b1_9b/lab27/r5/harness_r5; SOLV=$WO/dopt/solvers
MODEL=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
M=${M:?M unset}; PF=${PF:?PF unset}; URLS=${URLS:?URLS unset}; ADAPTER=${ADAPTER:?ADAPTER unset}
mkdir -p $M/logs $M/runs/sft
log() { echo "=== $(date '+%F %T') $*" | tee -a $M/LOG.txt; }
export TMPDIR=${ORCH_TMP:-$M/tmp} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p $TMPDIR
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
ASHA=$(sha1sum < $ADAPTER/adapter_model.safetensors | cut -c1-12)
RANK=$($HPY -c "import json; c=json.load(open('$ADAPTER/adapter_config.json')); print(c.get('r'), c.get('lora_alpha'))")
log "cs3 on $PF ($(wc -l < $PF) problem(s), sha256 $(sha256sum < $PF | cut -c1-16)); adapter $ADAPTER sha1 $ASHA r/alpha $RANK; $URLS"
if [ ! -f $M/solver.checked ]; then
  $HPY -m dopt.solver_check $PF --per source --n 1 --out $M/solver_check.json > $M/logs/solver_check.log 2>&1 \
    || { log "ABORT: SOLVER MISMATCH (logs/solver_check.log)"; exit 8; }
  touch $M/solver.checked; log "solver check exact"
fi
RC=1
for t in 1 2 3; do
  $HPY -m dopt.cli llm --problems $PF --base-url $URLS --model sft9b_r3 --tokenizer $MODEL --method cs3_qwen35_9b \
    --actor-id "Qwen/Qwen3.5-9B@c2022362+run3-adapter@$ASHA" --checkpoint "$ADAPTER sha1 $ASHA r/alpha $RANK" \
    --seeds 3 --concurrency 30 --think-budget 8000 --answer-cap 1024 --max-model-len 131072 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --no-token-ids \
    --out $M/runs/sft/episodes_T4 >> $M/logs/client.log 2>&1
  RC=$?
  log "client attempt $t exit $RC ($(tail -1 $M/logs/client.log | cut -c1-200))"
  [ $RC -eq 0 ] && break
done
[ $RC -eq 0 ] || exit $RC
$HPY -m dopt.cli verify --episodes $M/runs/sft/episodes_T4 --problems $PF --workers 16 \
  --out $M/runs/sft/verify_T4.json > $M/logs/verify.log 2>&1
$HPY -m dopt.cli score --episodes $M/runs/sft/episodes_T4 --out $M/runs/sft/score_T4.json >> $M/logs/verify.log 2>&1
log "verify: $(head -c 140 $M/runs/sft/verify_T4.json | tr -d '\n')"

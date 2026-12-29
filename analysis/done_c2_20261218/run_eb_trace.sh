#!/bin/bash
# Criterion 3: EngiBench Beams2D + HeatConduction2D, 10 conditions each, seeds 0-2, on trace (one A40, partition batch).
# Setup = the stored base-9B seed-0 reading (small_base_scout REPORT section 3; repo_scout/slurm/dopt_scout_trace_v2.sh,
# job 776779): harness repo_scout (for these families identical to the line's 55159df: context, episode, fmt, parse, env,
# score, families/engibench2d and bench/engibench2d unchanged), the first 10 records of each harness_all file, B 40,
# thinking force-closed at 8,000, answer cap 1,024, k_recent 3, max-model-len 131072, model-card sampling, no finisher.
# HeatConduction2D runs one client process per condition (the adapter chdirs into its container work folder).
#   ARM base : base Qwen3.5-9B@c2022362 served as "cand" exactly as seed 0; the 20 stored seed-0 episodes are copied in
#              (md5-checked) and skipped, so only seeds 1 and 2 run.
#   ARM cs3  : the same base with the round-3 LoRA run3/final (sha1 072eadbc1d5d, r 64) as module "sft9b_r3", served as
#              cs3's stored held-out episodes were (code_r3/dopt9b_measure_r3.sh); seeds 0-2.
# Restartable: finished episodes are skipped, partial ones resume from their per-decision checkpoints.
set -uo pipefail
#   ARM fcr1g17 (12-29): the head, bf16 merged copy (see below); seeds 0-2.
ARM=${1:?base|cs3|fcr1g17}
S=/trace/scratch/biosimmlab/wxu2/dopt
B=/trace/scratch/biosimmlab/wxu2/dopt_bench
O=$S/scout
CODE=$S/repo_scout
W=$S/done_c3
OUT=$W/eb_$ARM
HPY=$S/envs/harness/bin/python
EPY=$O/env/ebclient/bin/python
VPY=$O/env/vllm_cu129/bin/python
SAMPLING="--temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5"
unset PYTHONPATH PYTHONHOME
export HF_HOME=$S/hf/home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
export PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg TMPDIR=$S/tmp PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export CONTAINER_RUNTIME=apptainer APPTAINER_CACHEDIR=$B/cache/apptainer
mkdir -p $OUT/logs $OUT/state $OUT/episodes $TMPDIR
log() { echo "=== $(date '+%F %T') $*"; }
cd $CODE
[ -f dopt/FORMAT_V2 ] || { log "ABORT: $CODE lacks dopt/FORMAT_V2"; exit 3; }
MODEL=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
[ -s $MODEL/config.json ] || { log "ABORT: $MODEL missing"; exit 2; }
for F in beams2d heatconduction2d; do head -n 10 $O/data/engibench_${F}_harness_all.jsonl > $OUT/state/problems_eb_$F.jsonl; done
SEED0=$O/runs/qwen35_9b/episodes/base_qwen35_9b
# the 10 + 10 conditions are those of the stored seed-0 episodes (problem ids and problem sha)
$HPY - $OUT/state/problems_eb_beams2d.jsonl $OUT/state/problems_eb_heatconduction2d.jsonl $SEED0 <<'EOF' || { log "ABORT: conditions differ from seed 0"; exit 4; }
import glob, hashlib, json, sys
ids = [json.loads(l)["problem_id"] for f in sys.argv[1:3] for l in open(f) if l.strip()]
hs = {}
for f in glob.glob(sys.argv[3] + "/engibench_*__s0.jsonl"):
    h = json.loads(open(f).readline()); hs[h["problem_id"]] = h.get("problem_sha")
assert len(ids) == 20 and sorted(ids) == sorted(hs), (len(ids), sorted(set(ids) ^ set(hs)))
print("20 conditions = the stored seed-0 set")
EOF
if [ $ARM = base ]; then
  METHOD=base_qwen35_9b; SERVED=cand; ACTOR=Qwen/Qwen3.5-9B; CKPT=""
  D=$OUT/episodes/$METHOD; mkdir -p $D
  for f in $SEED0/engibench_*__s0.jsonl; do
    [ -s $D/$(basename $f) ] || cp -p $f $D/
    [ "$(md5sum < $f)" = "$(md5sum < $D/$(basename $f))" ] || { log "ABORT: seed-0 copy differs: $f"; exit 5; }
  done
  LORA=""
elif [ $ARM = fcr1g17 ]; then
  # head fcr1g17 (coordinator 12-29 00:50): the bf16 merged copy served for the drc seed blocks (trace copy of
  # gdrive:dopt_backup/drc/storage/done_c2/models/merged_fcr1g17, md5-checked), no LoRA, served as "cand", its own
  # tokenizer; everything else as the base and cs3 arms.
  MODEL=$W/merged_fcr1g17
  [ -f $MODEL/.trace_ok ] && [ -s $MODEL/MERGE.json ] || { log "ABORT: $MODEL incomplete"; exit 6; }
  METHOD=fcr1_qwen35_9b_g17; SERVED=cand
  # actor id goes unquoted into COMMON: no spaces (job 811229 failed on a spaced id before any episode)
  ACTOR="Qwen/Qwen3.5-9B@c2022362+fcr1-step17-adapter@67fe0ef47b02+merged_on_pkb1g18"
  CKPT="fcr1 step 17 (fcr1/ckpt_gpg/global_step_17/actor) (LoRA r/alpha 64 128.0, merged bf16 on the fcr1 start 'pkb1g18', /project/community/wxu2/dopt_b1_9b/merged_pkb1g18; trace copy of drc done_c2/models/merged_fcr1g17)"
  LORA=""
else
  METHOD=cs3_qwen35_9b; SERVED=sft9b_r3; ACTOR="Qwen/Qwen3.5-9B@c2022362+run3-adapter@072eadbc1d5d"
  AD=$W/cs3_run3_final
  [ "$(sha1sum < $AD/adapter_model.safetensors | cut -c1-12)" = 072eadbc1d5d ] || { log "ABORT: adapter sha1"; exit 6; }
  CKPT="run3/final sha1 072eadbc1d5d r/alpha 64 32 (trace copy of gdrive:dopt_backup/drc/home/dopt_9b/run3/final)"
  LORA="--enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules sft9b_r3=$AD"
fi
log "$ARM: $METHOD served as $SERVED on $(hostname); sampling: $SAMPLING"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
PORT=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( export VLLM_NO_USAGE_STATS=1 VLLM_CACHE_ROOT=$S/cache/vllm_c3_$ARM XDG_CACHE_HOME=$S/cache/xdg_c3_$ARM
  export TRITON_CACHE_DIR=$S/cache/triton_c3_$ARM TORCHINDUCTOR_CACHE_DIR=$S/cache/inductor_c3_$ARM
  export CUDA_HOME=/trace/packages/cuda/12.8 FLASHINFER_WORKSPACE_BASE=$S/cache/flashinfer
  export VLLM_USE_FLASHINFER_SAMPLER=0
  export PATH=/trace/packages/cuda/12.8/bin:$(dirname $VPY):$PATH
  exec setsid $VPY -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name cand \
    --host 127.0.0.1 --port $PORT --dtype bfloat16 \
    --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs ${SEQS:-24} \
    --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' $LORA ) > $OUT/logs/vllm.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited"; tail -40 $OUT/logs/vllm.log; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
  sleep 15
done
log "server ready on 127.0.0.1:$PORT ($(( $(date +%s) - T0 )) s)"
grep -E "KV cache|Maximum concurrency" $OUT/logs/vllm.log | tail -2
COMMON="--base-url http://127.0.0.1:$PORT/v1 --model $SERVED --tokenizer $MODEL --method $METHOD --actor-id $ACTOR
  --seeds 3 --think-budget 8000 --answer-cap 1024 --max-model-len 131072 --no-token-ids $SAMPLING --out $OUT/episodes"
# Beams2D in one process (3 seeds x 10 conditions)
PYTHONPATH=$CODE $EPY -m dopt.cli llm --problems $OUT/state/problems_eb_beams2d.jsonl --concurrency ${CB:-10} $COMMON \
  ${CKPT:+--checkpoint "$CKPT"} > $OUT/logs/client_eb_beams2d.log 2>&1 &
PIDS="$!"
hc2d_one() {
  local i=$1 P1=$OUT/state/hc2d_$1.jsonl
  PYTHONPATH=$CODE ENGIBENCH_WORKDIR=$OUT/hc2d_work/$i ENGIBENCH_SIF=$B/images/pyadjoint_master.sif \
    $EPY -m dopt.cli llm --problems $P1 --concurrency 1 $COMMON ${CKPT:+--checkpoint "$CKPT"} > $OUT/logs/client_eb_hc2d_$i.log 2>&1
}
export -f hc2d_one; export OUT CODE B EPY COMMON CKPT
i=0
while read -r line; do
  [ -n "$line" ] || continue
  i=$((i + 1)); echo "$line" > $OUT/state/hc2d_$i.jsonl
done < $OUT/state/problems_eb_heatconduction2d.jsonl
( seq 1 $i | xargs -P ${PH:-10} -I{} bash -c 'hc2d_one {}' ) &
PIDS="$PIDS $!"
log "clients: $PIDS"
for p in $PIDS; do wait $p; done
log "clients done: $(ls $OUT/episodes/$METHOD/*.jsonl 2>/dev/null | wc -l) finished episodes, $(ls $OUT/episodes/$METHOD/*.partial 2>/dev/null | wc -l) partial"
kill -TERM -- -$SP 2>/dev/null; sleep 10
PYTHONPATH=$CODE $EPY -m dopt.cli score --episodes $OUT/episodes --out $OUT/score.json > $OUT/logs/score.log 2>&1 || log "score failed"
[ "$(ls $OUT/episodes/$METHOD/*.jsonl | wc -l)" -eq 60 ] || { log "INCOMPLETE: fewer than 60 episodes"; exit 9; }
# replay verification runs after both arms, on CPU (HeatConduction2D needs one container work folder per process)
log "done $ARM"

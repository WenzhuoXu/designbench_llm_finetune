#!/bin/bash
# Small-base scout (coordinator 12-03): one 7-10B candidate as a base arm on trace (one A40, biosimmlab).
# Same harness and settings as the Qwen3.8-27B base arm (format v2, B 40, thinking force-closed at 8,000,
# answer cap 1,024, k_recent 3, template-default thinking, render kwargs {preserve_thinking: False},
# max-model-len 131072, seed 0); sampling = the candidate's model card / generation_config.
#   train  : the 12 T2 train problems of teacher_select + 3 each of T1/T3/T4 (teacher_gpt batch1), where
#            Flash episodes exist -> paired Flash - candidate.
#   heldout: EngiBench Beams2D + HeatConduction2D (held out whole, spec_v1 §1), first NEB distinct test
#            conditions each; HC2D runs one client process per problem (the adapter chdirs into its
#            container work folder, so it cannot share a process).
# Usage: sbatch -p biosimmlab --gres=gpu:a40:1 -c 32 --mem=160G -t 1-00:00:00 slurm/dopt_scout_trace.sh SLUG HF_REPO "SAMPLING"
#   e.g. SLUG=qwen35_9b HF_REPO=Qwen/Qwen3.5-9B SAMPLING="--temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5"
# Restartable: finished episodes are skipped, partial ones resume from their per-decision checkpoints.
# v2: at most CT + CB + PH episodes at once (default 8 + 4 + 4 = 16) so that the running episodes' prompt
# prefixes fit the A40's KV cache (with all 41 at once, the Qwen3.5-9B arm's prefix-cache hit rate fell
# from 36% to 0 as prompts grew past ~1M tokens in total). Batching does not change any episode's
# sampling seeds or results.
set -uo pipefail
SLUG=$1; REPO=$2; SAMPLING=$3
NEB=${NEB:-10}
S=/trace/scratch/biosimmlab/wxu2/dopt
B=/trace/scratch/biosimmlab/wxu2/dopt_bench
O=$S/scout
CODE=$S/repo_scout
OUT=$O/runs/$SLUG
HPY=$S/envs/harness/bin/python
EPY=$O/env/ebclient/bin/python
V4=$S/data/families/v4
T2IDS=T2_naca_0002,T2_naca_0021,T2_naca_0033,T2_naca_0040,T2_naca_0056,T2_naca_0058,T2_naca_0069,T2_naca_0076,T2_naca_0165,T2_naca_0211,T2_naca_0230,T2_naca_0248
B1IDS=T1_ldo_folded_cascode_0086,T1_Leung_NMCNR_Pin_3_0182,T1_Ramos_PFC_Pin_3_0087,T3_bridge_0257,T3_cantilever_0199,T3_tower_0015,T4_board_0035,T4_board_0039,T4_board_0050
unset PYTHONPATH PYTHONHOME
export HF_HOME=$S/hf/home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
export PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg TMPDIR=$S/tmp PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export CONTAINER_RUNTIME=apptainer APPTAINER_CACHEDIR=$B/cache/apptainer
mkdir -p $OUT/logs $OUT/state $TMPDIR
log() { echo "=== $(date '+%F %T') $*"; }
cd $CODE
[ -f dopt/FORMAT_V2 ] || { log "ABORT: $CODE lacks dopt/FORMAT_V2"; exit 3; }
MODEL=$($HPY -c "from huggingface_hub import snapshot_download as s; print(s('$REPO', local_files_only=True))") \
  || { log "ABORT: $REPO not in $HF_HOME"; exit 2; }
log "$SLUG: $REPO at $MODEL on $(hostname); sampling: $SAMPLING"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# problems (train subset, Flash episodes exist for each)
$HPY - "$V4" "$T2IDS,$B1IDS" "$OUT/state/problems_train.jsonl" <<'EOF'
import json, sys
v4, ids, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
rows = {}
for F in ("T1", "T2", "T3", "T4"):
    for l in open(f"{v4}/{F}/train.jsonl"):
        if l.strip():
            r = json.loads(l); rows[r["problem_id"]] = r
with open(out, "w") as f:
    for i in ids:
        f.write(json.dumps(rows[i]) + "\n")
print(len(ids), "train problems")
EOF
for F in beams2d heatconduction2d; do head -n $NEB $O/data/engibench_${F}_harness_all.jsonl > $OUT/state/problems_eb_$F.jsonl; done

# server: vLLM 0.29.0 +cu129 wheel (torch 2.13.0+cu129) in a venv. trace's A40 nodes run driver 545.23
# (CUDA 12.3), too old for the CUDA 13 vllm-openai:v0.29.0 image the B1 stack uses.
VPY=${VPY:-$O/env/vllm_cu129/bin/python}
PORT=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
SEQS=${SEQS:-24}
( export VLLM_NO_USAGE_STATS=1 VLLM_CACHE_ROOT=$S/cache/vllm_$SLUG XDG_CACHE_HOME=$S/cache/xdg_$SLUG
  export TRITON_CACHE_DIR=$S/cache/triton_$SLUG TORCHINDUCTOR_CACHE_DIR=$S/cache/inductor_$SLUG
  # FlashInfer JIT-compiles kernels at engine start and needs nvcc: trace's cuda/12.8 module (SASS for sm_86
  # runs on the 12.3 driver under minor-version compatibility)
  export CUDA_HOME=/trace/packages/cuda/12.8 FLASHINFER_WORKSPACE_BASE=$S/cache/flashinfer
  # FlashInfer's JIT top-k/top-p kernel fails to load on driver 545 ("device kernel image is invalid");
  # vLLM's PyTorch top-k/top-p sampler draws from the same distribution
  export VLLM_USE_FLASHINFER_SAMPLER=0
  export PATH=/trace/packages/cuda/12.8/bin:$(dirname $VPY):$PATH
  exec setsid $VPY -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name cand \
    --host 127.0.0.1 --port $PORT --dtype bfloat16 \
    --max-model-len 131072 --gpu-memory-utilization ${UTIL:-0.90} --max-num-seqs $SEQS \
    --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' ) > $OUT/logs/vllm.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited"; tail -40 $OUT/logs/vllm.log; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
  sleep 15
done
log "server ready on 127.0.0.1:$PORT ($(( $(date +%s) - T0 )) s)"
grep -E "KV cache|Maximum concurrency|max_num_seqs" $OUT/logs/vllm.log | tail -3

COMMON="--base-url http://127.0.0.1:$PORT/v1 --model cand --tokenizer $MODEL --method base_$SLUG --actor-id $REPO
  --seeds 1 --think-budget 8000 --answer-cap 1024 --max-model-len 131072 --no-token-ids $SAMPLING"
# train arm (T1-T4 solvers in the harness env)
CT=${CT:-8}; CB=${CB:-4}; PH=${PH:-4}
$HPY -m dopt.cli llm --problems $OUT/state/problems_train.jsonl --concurrency $CT $COMMON --out $OUT/episodes \
  > $OUT/logs/client_train.log 2>&1 &
PIDS="$!"
# held-out arm: Beams2D in one process; HeatConduction2D one process per problem
PYTHONPATH=$CODE $EPY -m dopt.cli llm --problems $OUT/state/problems_eb_beams2d.jsonl --concurrency $CB $COMMON \
  --out $OUT/episodes > $OUT/logs/client_eb_beams2d.log 2>&1 &
PIDS="$PIDS $!"
# HeatConduction2D: one process per problem, PH at a time
hc2d_one() {
  local i=$1 P1=$OUT/state/hc2d_$1.jsonl
  PYTHONPATH=$CODE ENGIBENCH_WORKDIR=$OUT/hc2d_work/$i ENGIBENCH_SIF=$B/images/pyadjoint_master.sif     $EPY -m dopt.cli llm --problems $P1 --concurrency 1 $COMMON --out $OUT/episodes > $OUT/logs/client_eb_hc2d_$i.log 2>&1
}
export -f hc2d_one; export OUT CODE B EPY COMMON
i=0
while read -r line; do
  [ -n "$line" ] || continue
  i=$((i + 1)); echo "$line" > $OUT/state/hc2d_$i.jsonl
done < $OUT/state/problems_eb_heatconduction2d.jsonl
( seq 1 $i | xargs -P $PH -I{} bash -c 'hc2d_one {}' ) &
PIDS="$PIDS $!"
log "clients: $PIDS"
for p in $PIDS; do wait $p; done
log "clients done: train '$(tail -1 $OUT/logs/client_train.log | cut -c1-160)'"
kill -TERM -- -$SP 2>/dev/null; sleep 10
# score (S_20, S_B per episode) and the thinking / format summary
$HPY -m dopt.cli score --episodes $OUT/episodes --out $OUT/score_train.json > $OUT/logs/score.log 2>&1 || log "score failed"
log "done; backup"
~/bin/gbk.sh $OUT trace/scratch/dopt/scout/runs/$SLUG keep

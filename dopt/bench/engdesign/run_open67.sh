#!/bin/bash
# All 67 EngDesign-Open tasks against an OpenAI-compatible endpoint (vLLM), using the
# official driver evaluation/evaluate_llm.py with engdesign_qwen_vllm.patch applied.
# The official CLI runs its task list one task at a time; this script only splits the 67
# tasks into SHARDS disjoint --task_list groups and runs one official CLI per group.
#
#   BASE_URL=http://HOST:PORT/v1 MODEL=Qwen3.8-27B ENGDESIGN_SEND_IMAGES=0 K=3 SHARDS=8 \
#     bash run_open67.sh
#
# Needs: the image (install.sh), the patch next to this script, network access to BASE_URL.
set -euo pipefail
# Caches off /trace/home (coordinator storage rule 12-02); set after any `module load`.
DOPT_CACHE=${DOPT_BENCH_CACHE:-/trace/scratch/biosimmlab/wxu2/dopt_bench/cache}
export CONDA_PKGS_DIRS=$DOPT_CACHE/conda_pkgs PIP_CACHE_DIR=$DOPT_CACHE/pip XDG_CACHE_HOME=$DOPT_CACHE/xdg APPTAINER_CACHEDIR=$DOPT_CACHE/apptainer UV_CACHE_DIR=$DOPT_CACHE/uv
: "${BASE_URL:?set BASE_URL=http://HOST:PORT/v1}"
: "${ENGDESIGN_SEND_IMAGES:?set ENGDESIGN_SEND_IMAGES=1 if the served model takes images, else 0}"
MODEL=${MODEL:-Qwen3.8-27B}           # must equal vLLM --served-model-name; must start with "Qwen"
K=${K:-3}                             # trials per task (paper: 3)
SHARDS=${SHARDS:-8}
API_KEY=${API_KEY:-EMPTY}
ENGDESIGN_TIMEOUT=${ENGDESIGN_TIMEOUT:-7200}   # seconds per request
ENGDESIGN_MAX_TOKENS=${ENGDESIGN_MAX_TOKENS:-} # empty = server default (max_model_len - prompt)
SCR=${SCR:-/trace/scratch/biosimmlab/wxu2/dopt_bench}
ENV=${ENV:-$SCR/envs/engdesign}
SIF=${SIF:-$ENV/engdesign.sif}
REPO=${REPO:-/trace/home/wxu2/dopt/bench/repo/EngDesign}
HERE=$(cd "$(dirname "$0")" && pwd)
PATCH=${PATCH:-$HERE/engdesign_qwen_vllm.patch}
RUN=${RUN:-$SCR/runs/engdesign/$(date +%Y%m%d-%H%M%S)_${MODEL}_k${K}}
unset PYTHONPATH PYTHONHOME

mkdir -p "$RUN/home" "$RUN/shards"
# Xvfb (non-root) will not create its socket dir itself; the container shares the host /tmp.
mkdir -p /tmp/.X11-unix 2>/dev/null && chmod 1777 /tmp/.X11-unix 2>/dev/null || true
if [ ! -d "$RUN/EngDesign" ]; then
  rsync -a --exclude .git "$REPO/" "$RUN/EngDesign/"
  (cd "$RUN/EngDesign" && patch -p1 < "$PATCH")
  # The repo ships the authors' logs in <task>/logs; its README asks to rename them first.
  for d in "$RUN"/EngDesign/EngDesign-Open/*/; do
    [ -d "$d/logs" ] && mv "$d/logs" "$d/logs_authors"
  done
fi
echo "run dir: $RUN"
{ echo "date=$(date -Is) model=$MODEL base_url=$BASE_URL k=$K shards=$SHARDS send_images=$ENGDESIGN_SEND_IMAGES"
  echo "timeout=$ENGDESIGN_TIMEOUT max_tokens=${ENGDESIGN_MAX_TOKENS:-server-default}"
  echo "repo_head=$(git -C "$REPO" rev-parse HEAD) patch_md5=$(md5sum < "$PATCH" | cut -c1-32)"
  echo "sif=$(readlink -f "$SIF")"; } > "$RUN/run_config.txt"

TASKS=${TASKS:-$(ls "$RUN/EngDesign/EngDesign-Open" | grep -v '^__' | sort)}
mapfile -t ALL < <(printf '%s\n' $TASKS)
echo "${#ALL[@]} tasks"

pids=()
for ((s = 0; s < SHARDS; s++)); do
  group=()
  for ((i = s; i < ${#ALL[@]}; i += SHARDS)); do group+=("${ALL[$i]}"); done
  [ ${#group[@]} -eq 0 ] && continue
  echo "shard $s: ${group[*]}" | tee -a "$RUN/shards/plan.txt"
  apptainer exec --cleanenv --home "$RUN/home:/home/engdesign" \
    --bind "$RUN/EngDesign:/app" --pwd /app \
    --env "ENGDESIGN_SEND_IMAGES=$ENGDESIGN_SEND_IMAGES,ENGDESIGN_TIMEOUT=$ENGDESIGN_TIMEOUT,ENGDESIGN_MAX_TOKENS=$ENGDESIGN_MAX_TOKENS" \
    "$SIF" \
    xvfb-run -a -e /dev/stdout --server-args="-screen 0 1024x768x24" \
    python3 evaluation/evaluate_llm.py \
      --model "$MODEL" \
      --api_key "$API_KEY" \
      --base_url "$BASE_URL" \
      --task_dir ./EngDesign-Open \
      --task_list "${group[@]}" \
      --k "$K" > "$RUN/shards/shard_$s.log" 2>&1 &
  pids+=($!)
  sleep 3   # xvfb-run -a picks a free display; stagger the starts
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done

apptainer exec --cleanenv --bind "$RUN:/rundir" --bind "$HERE:/scripts" "$SIF" \
  python3 /scripts/aggregate.py --task_dir /rundir/EngDesign/EngDesign-Open --model "$MODEL" \
    --k "$K" --tasks "${ALL[@]}" --out /rundir > "$RUN/aggregate_stdout.txt" 2>&1 || rc=1
cat "$RUN/aggregate_stdout.txt"
echo "RUN_DONE rc=$rc dir=$RUN"
exit $rc

#!/bin/bash
# End-to-end run of the official CLI (patched for Qwen/vLLM) with FIXED answers on CPU:
# replay_endpoint.py serves, per task, the best re-scored saved answer from the authors' logs
# (answers.json from score_saved.py) on 127.0.0.1; run_open67.sh then runs the official
# evaluate_llm.py over the tasks exactly as for the real model (k=1).
#   sbatch -p cpuonly-debug -c 8 --mem=48G -t 03:00:00 e2e_replay_job.sh
set -euo pipefail
# Caches off /trace/home (coordinator storage rule 12-02); set after any `module load`.
DOPT_CACHE=${DOPT_BENCH_CACHE:-/trace/scratch/biosimmlab/wxu2/dopt_bench/cache}
export CONDA_PKGS_DIRS=$DOPT_CACHE/conda_pkgs PIP_CACHE_DIR=$DOPT_CACHE/pip XDG_CACHE_HOME=$DOPT_CACHE/xdg APPTAINER_CACHEDIR=$DOPT_CACHE/apptainer UV_CACHE_DIR=$DOPT_CACHE/uv
SCR=${SCR:-/trace/scratch/biosimmlab/wxu2/dopt_bench}
ENV=${ENV:-$SCR/envs/engdesign}
SIF=$ENV/engdesign.sif
HERE=$ENV/scripts
ANSWERS=${ANSWERS:-$SCR/runs/engdesign/scoring_saved/out/answers.json}
RUN=${RUN:-$SCR/runs/engdesign/e2e_replay}
unset PYTHONPATH PYTHONHOME
rm -rf "$RUN"; mkdir -p "$RUN"
cp "$ANSWERS" "$RUN/answers.json"

PORT=$((20000 + RANDOM % 20000))
apptainer exec --cleanenv --bind "$RUN:/rundir" --bind "$HERE:/scripts" "$SIF" \
  python3 /scripts/replay_endpoint.py --answers /rundir/answers.json --port "$PORT" \
    --request_log /rundir/requests.jsonl > "$RUN/replay_endpoint.log" 2>&1 &
STUB=$!
trap 'kill $STUB 2>/dev/null || true' EXIT
for i in $(seq 30); do curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/v1/models"; echo

BASE_URL="http://127.0.0.1:$PORT/v1" MODEL=Qwen3.8-27B ENGDESIGN_SEND_IMAGES=1 K=1 \
  SHARDS=${SHARDS:-8} RUN="$RUN" TASKS="${TASKS:-}" bash "$HERE/run_open67.sh" || true

# Official log score vs the score the same answer got in the scoring-only pass.
apptainer exec --cleanenv --bind "$RUN:/rundir" "$SIF" python3 - <<'EOF'
import json, os
ans = json.load(open("/rundir/answers.json"))
td = "/rundir/EngDesign/EngDesign-Open"
rows = []
for t in sorted(os.listdir(td)):
    if t.startswith("__"): continue
    p = f"{td}/{t}/logs/{t}_log_Qwen3.8-27B_0.jsonl"
    e = json.loads(open(p).readline()) if os.path.exists(p) else None
    a = ans.get(t)
    rows.append({"task": t, "has_fixed_answer": a is not None,
                 "log_written": e is not None,
                 "api_failed": bool(e) and str(e.get("response","")).startswith("LLM API call failed"),
                 "e2e_passed": e and e.get("passed"), "e2e_score": e and e.get("score"),
                 "scoring_only_score": a and a["score"], "scoring_only_passed": a and a["passed"]})
json.dump(rows, open("/rundir/e2e_vs_scoring.json", "w"), indent=1)
n = len(rows)
print("tasks", n, "| fixed answer", sum(r["has_fixed_answer"] for r in rows),
      "| log written", sum(r["log_written"] for r in rows),
      "| api failed", sum(r["api_failed"] for r in rows),
      "| e2e score == scoring-only score", sum(1 for r in rows if r["has_fixed_answer"] and r["log_written"]
                                               and r["e2e_score"] == r["scoring_only_score"]))
for r in rows:
    if r["has_fixed_answer"] and (not r["log_written"] or r["e2e_score"] != r["scoring_only_score"]):
        print("DIFF", r)
EOF
echo E2E_DONE

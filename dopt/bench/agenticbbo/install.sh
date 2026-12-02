#!/usr/bin/env bash
# Install AgenticBBO-Bench (github.com/lamda-bbo/agentic-bbo @ a93ba3f) for the five
# frozen frontier cases, on a host WITHOUT a Docker daemon (apptainer substitute).
# Re-runnable: every stage skips work that is already done. CPU only; no model server.
#
#   bash install.sh                       # all stages
#   STAGES="venv codex" bash install.sh   # selected stages
#
# Paths come from env.sh (override ABBO_ROOT / ABBO_REPO to reproduce elsewhere).
# On trace this ran as a cpuonly-debug job (see README.md for the job ids and logs).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

REPO_COMMIT=a93ba3fc1b53246a81646552f1af54881c349493
UV_PIN="${UV_PIN:-0.13.12}"      # versions resolved by the first install on trace (job 774294)
GDOWN_PIN="${GDOWN_PIN:-6.5.2}"
PY_SERIES="${PY_SERIES:-3.11.18}" # uv-managed CPython used on trace
CODEX_URL="https://github.com/openai/codex/releases/download/rust-v${ABBO_CODEX_VERSION}/codex-x86_64-unknown-linux-musl.tar.gz"
AGENT_TAG="agentic-bbo-frontier-agent:v2"
AGENT_SIF="$ABBO_IMAGES/agentic-bbo-frontier-agent_v2.sif"
DBTUNE_TAG="agentbbo-surrogate-http-py37:v1"
DBTUNE_SIF="$ABBO_IMAGES/agentbbo-surrogate-http-py37_v1.sif"
HOME_LINK_ROOT="${HOME_LINK_ROOT:-/trace/home/wxu2/dopt/bench}"   # documented paths -> scratch
STAGES="${STAGES:-dirs uv venv codex images shim dbtune_data check dryrun sample wire}"
VERSIONS="$ABBO_ENV/VERSIONS"

say() { echo "[$(date '+%F %T')] $*"; }
record() { mkdir -p "$ABBO_ENV"; echo "$*" | tee -a "$VERSIONS"; }

stage_dirs() {
  mkdir -p "$ABBO_ENV" "$ABBO_DATA" "$ABBO_RUNS" "$ABBO_IMAGES" "$APPTAINER_CACHEDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR"
  if [ -d "$HOME_LINK_ROOT" ]; then
    for kind in envs data runs; do
      mkdir -p "$HOME_LINK_ROOT/$kind"
      link="$HOME_LINK_ROOT/$kind/agenticbbo"; target="$ABBO_ROOT/$kind/agenticbbo"
      if [ -L "$link" ]; then :; elif [ -e "$link" ]; then
        if [ -z "$(ls -A "$link")" ]; then rmdir "$link"; ln -s "$target" "$link"; else say "WARNING: $link exists and is not empty; left as is"; fi
      else ln -s "$target" "$link"; fi
    done
  fi
  [ "$(git -C "$ABBO_REPO" rev-parse HEAD)" = "$REPO_COMMIT" ] || { say "repo HEAD is not $REPO_COMMIT"; exit 1; }
  [ -z "$(git -C "$ABBO_REPO" status --porcelain)" ] || say "WARNING: repo checkout has local changes"
}

stage_uv() {
  # Bootstrap venv only for uv and gdown; the benchmark env itself is built by uv.
  if [ ! -x "$ABBO_ENV/bootstrap/bin/uv" ]; then
    if command -v module >/dev/null 2>&1; then module load python/3.11.2 || true; fi
    unset PYTHONPATH PYTHONHOME
    python3 -m venv "$ABBO_ENV/bootstrap"
    "$ABBO_ENV/bootstrap/bin/python" -m pip install --upgrade pip
    "$ABBO_ENV/bootstrap/bin/python" -m pip install "uv${UV_PIN:+==$UV_PIN}" "gdown${GDOWN_PIN:+==$GDOWN_PIN}"
  fi
  record "uv: $("$ABBO_ENV/bootstrap/bin/uv" --version)"
  record "gdown: $("$ABBO_ENV/bootstrap/bin/python" -m pip show gdown | awk '/^Version/{print $2}')"
}

stage_venv() {
  # Exact export of commit $REPO_COMMIT to $ABBO_SRC (scratch), so builds and editable metadata
  # never write into the home checkout. Then `uv sync` from the repository's own uv.lock
  # (--frozen: no re-resolution) with a uv-managed CPython 3.11 and the extras the five frontier
  # cases need: hpo (scikit-learn; HPO evaluator) and molecular (RDKit; GuacaMol evaluator).
  # BBOB (coco-experiment) and BBOPlace (bundled repair bundles) are core dependencies.
  if [ ! -f "$ABBO_SRC/pyproject.toml" ]; then
    mkdir -p "$ABBO_SRC"
    git -C "$ABBO_REPO" archive "$REPO_COMMIT" | tar -x -C "$ABBO_SRC"
    echo "$REPO_COMMIT" > "$ABBO_SRC/.source_commit"
  fi
  cd "$ABBO_SRC"
  UV_PYTHON_INSTALL_DIR="$ABBO_ENV/python" UV_PROJECT_ENVIRONMENT="$ABBO_ENV/venv" UV_LINK_MODE=copy \
    "$ABBO_ENV/bootstrap/bin/uv" sync --frozen --python "$PY_SERIES" --python-preference only-managed \
      --extra hpo --extra molecular
  cd - >/dev/null
  record "python: $("$ABBO_ENV/venv/bin/python" -VV | head -1)"
  "$ABBO_ENV/venv/bin/python" - <<'PY' | tee -a "$VERSIONS"
import importlib.metadata as m
for d in ("agentic-bbo-benchmark","numpy","scipy","cma","coco-experiment","matplotlib","scikit-learn","joblib","rdkit"):
    print(f"pkg {d}=={m.version(d)}")
PY
}

stage_codex() {
  d="$ABBO_ENV/codex/$ABBO_CODEX_VERSION"
  if [ ! -x "$d/codex" ]; then
    mkdir -p "$d/download"
    curl -fsSL --retry 3 -o "$d/download/codex.tar.gz" "$CODEX_URL"
    tar -xzf "$d/download/codex.tar.gz" -C "$d/download"
    bin="$(find "$d/download" -maxdepth 2 -type f -name 'codex-x86_64-unknown-linux-musl' | head -1)"
    [ -n "$bin" ] || { say "codex binary not found in archive"; ls -la "$d/download"; exit 1; }
    mv "$bin" "$d/codex"; chmod 755 "$d/codex"
    rm -f "$d/download/codex.tar.gz"
  fi
  [ "$(head -c 4 "$d/codex" | od -An -c | tr -d ' ')" = "177ELF" ] || { say "codex is not an ELF"; exit 1; }
  record "codex: $("$d/codex" --version) sha256=$(sha256sum "$d/codex" | cut -c1-64) url=$CODEX_URL"
}

build_sif() { # $1=def $2=context $3=sif
  local def="$1" ctx="$2" sif="$3" tmpdef
  if [ -f "$sif" ]; then say "exists: $sif"; return; fi
  tmpdef="$(mktemp --suffix=.def)"
  sed "s#@CTX@#$ctx#g" "$def" > "$tmpdef"
  export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${TMPDIR:-/tmp}/apptainer-build-$(id -u)}"
  mkdir -p "$APPTAINER_TMPDIR"
  apptainer build --fakeroot "$sif.partial" "$tmpdef"
  mv "$sif.partial" "$sif"
  rm -f "$tmpdef"
}

stage_images() {
  build_sif "$SCRIPT_DIR/agent_process_control.def" "$ABBO_SRC" "$AGENT_SIF"
  build_sif "$SCRIPT_DIR/dbtune_surrogate_py37.def" "$ABBO_SRC/bbo/tasks/dbtune" "$DBTUNE_SIF"
  for s in "$AGENT_SIF" "$DBTUNE_SIF"; do
    record "image: $(basename "$s") $(du -h "$s" | cut -f1) sha256=$(sha256sum "$s" | cut -c1-64)"
    apptainer inspect --deffile "$s" | grep -E '^(Bootstrap|From)' | sed 's/^/  /' | tee -a "$VERSIONS"
  done
}

stage_shim() {
  mkdir -p "$ABBO_ENV/shim"
  install -m 755 "$SCRIPT_DIR/docker-apptainer-shim.sh" "$ABBO_ENV/shim/docker"
  {
    echo "$AGENT_TAG $AGENT_SIF $(sha256sum "$AGENT_SIF" | cut -c1-64)"
    echo "$DBTUNE_TAG $DBTUNE_SIF $(sha256sum "$DBTUNE_SIF" | cut -c1-64)"
  } > "$ABBO_ENV/shim/images.conf"
  cat "$ABBO_ENV/shim/images.conf"
  [ "$(command -v docker)" = "$ABBO_ENV/shim/docker" ] || { say "shim not first on PATH"; exit 1; }
  docker info --format '{{.ServerVersion}}'
  docker image inspect "$AGENT_TAG"
}

stage_dbtune_data() {
  # Only SYSBENCH_all.joblib is needed (frontier task knob_http_surrogate_sysbench_all).
  mkdir -p "$BBO_DBTUNE_ASSETS"
  cp -n "$ABBO_SRC"/bbo/tasks/dbtune/assets/*.json "$ABBO_SRC"/bbo/tasks/dbtune/assets/README.md "$BBO_DBTUNE_ASSETS"/
  "$ABBO_ENV/bootstrap/bin/python" -I "$SCRIPT_DIR/fetch_dbtune_checkpoint.py" "$BBO_DBTUNE_ASSETS" SYSBENCH_all.joblib
  record "dbtune checkpoint: $(cat "$BBO_DBTUNE_ASSETS/SHA256SUMS.checkpoints")"
}

stage_check() {
  cd "$ABBO_RUNS"
  export PYTHONDONTWRITEBYTECODE=1
  # The repository's own frozen-asset checksum + task-contract check (no objective calls).
  python -m bbo.experiments.verify_assets
  # Agent container launched through the harness's own docker argv (see check_container.py).
  python "$SCRIPT_DIR/check_container.py" "$ABBO_RUNS/install_check_container.json" >/dev/null && say "container check passed" \
    || { say "container check FAILED"; cat "$ABBO_RUNS/install_check_container.json"; exit 1; }
  # Host evaluator services for BBOPlace and DBTune.
  bash "$SCRIPT_DIR/start_services.sh" start
  curl -fsS -o "$ABBO_RUNS/install_placement_health.json" "$BBOPLACE_BASE_URL/health"
  curl -fsS -o "$ABBO_RUNS/install_dbtune_task.json" "$AGENTBBO_HTTP_SURROGATE_BASE_URL/task/knob_surrogate_sysbench_all"
  head -c 300 "$ABBO_RUNS/install_placement_health.json"; echo
  head -c 300 "$ABBO_RUNS/install_dbtune_task.json"; echo
  bash "$SCRIPT_DIR/start_services.sh" stop
  cd - >/dev/null
}

stage_wire() {
  # Records the exact upstream Chat Completions request for our profile through the full
  # harness path (container + Codex 0.153.4), against a loopback stub that answers 400.
  # Stops at the first model request: no submission, no objective evaluation.
  out="$ABBO_RUNS/wire_capture_qwen38_27b"
  rm -rf "$out"
  cd "$ABBO_RUNS"
  python "$SCRIPT_DIR/capture_wire_request.py" "$SCRIPT_DIR/qwen38_27b_vllm.json" "$out"
  cd - >/dev/null
}

stage_dryrun() {
  # The repository's --dry-run for each frontier case with our endpoint profile: validates the
  # profile, writes settings.json, shared_initial.json, runtime_audit.json and first_prompt.txt.
  # No model, service or objective call.
  export PYTHONDONTWRITEBYTECODE=1
  cd "$ABBO_RUNS"
  for task in hpo_bayesmark_digits_mlp_sgd knob_http_surrogate_sysbench_all guacamol_median1_smiles_demo bbob_f15_d10 bboplace_bigblue1_n32; do
    out="$ABBO_RUNS/dryrun_qwen38_27b/${task}__s2"
    [ -f "$out/first_prompt.txt" ] || python -m bbo.frontier.run --task "$task" --seed 2 --dry-run \
      --model-profile "$SCRIPT_DIR/qwen38_27b_vllm.json" --output "$out"
  done
  cd - >/dev/null
}

stage_sample() {
  # One frozen frontier case, its official seed, a non-LLM baseline the repository ships,
  # then the official scorer (bbo-score) with the frontier-panel GP/optimum references.
  out="$ABBO_RUNS/sample_random_bbob_f15_d10_s2"
  cd "$ABBO_RUNS"
  export PYTHONDONTWRITEBYTECODE=1
  if [ ! -f "$out/summary.json" ]; then
    python -m bbo.frontier.run --task bbob_f15_d10 --seed 2 --algorithm random --output "$out"
  fi
  # Cross-check of the BBOB upper reference: COCO's own f_opt for f15 at the seed-2 instance.
  python - <<'PY'
from bbo.tasks.synthetic.bbob import bbob_instance_for_seed, _official_bbob_best_value
i = bbob_instance_for_seed(2)
print(f"bbob f15 d10 seed 2 -> instance {i}, COCO f_opt = {_official_bbob_best_value(15, i)}")
PY
  bash "$SCRIPT_DIR/score_frontier.sh" "$out" bbob_f15_d10 | tee "$out/score.json"
  cd - >/dev/null
}

record "# install.sh run $(date '+%F %T') on $(hostname -s); stages: $STAGES"
for s in $STAGES; do say "=== stage $s"; "stage_$s"; done
say "done: $STAGES"

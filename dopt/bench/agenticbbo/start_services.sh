#!/usr/bin/env bash
# Host-side evaluator services for the frontier cases, without docker compose:
#   placement (BBOPlace bigblue1) : python -m bbo.tasks.bboplace.local_service   (README: direct alternative to compose)
#   dbtune   (Sysbench all knobs) : the docker_surrogate image as an apptainer SIF, assets bound read-only at /app/assets
# Usage: start_services.sh start|stop|status
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
source "$SCRIPT_DIR/env.sh"
SVC="${ABBO_SERVICE_DIR:-$ABBO_RUNS/services/$(hostname -s)}"
mkdir -p "$SVC"
DBTUNE_SIF="$ABBO_IMAGES/agentbbo-surrogate-http-py37_v1.sif"

alive() { [ -f "$SVC/$1.pid" ] && kill -0 "$(cat "$SVC/$1.pid")" 2>/dev/null; }
wait_http() { # $1=url
  for _ in $(seq 1 120); do curl -fsS -o /dev/null "$1" 2>/dev/null && return 0; sleep 1; done
  echo "service did not answer: $1" >&2; return 1
}

start() {
  if ! alive placement; then
    setsid nohup python -m bbo.tasks.bboplace.local_service --host 127.0.0.1 --port "$ABBO_PLACEMENT_PORT" \
      --audit-log "$SVC/placement_audit.jsonl" > "$SVC/placement.log" 2>&1 &
    echo $! > "$SVC/placement.pid"
  fi
  if ! alive dbtune; then
    # Same as compose: read-only image, assets read-only at /app/assets, port $ABBO_DBTUNE_PORT.
    # Differences: host network (the Flask server binds 0.0.0.0:$PORT on this node, compose publishes
    # only 127.0.0.1); /tmp is apptainer's contained session tmpfs instead of a docker tmpfs.
    APPTAINERENV_PORT="$ABBO_DBTUNE_PORT" setsid nohup apptainer run --containall --no-mount bind-paths \
      --bind "$BBO_DBTUNE_ASSETS:/app/assets:ro" "$DBTUNE_SIF" > "$SVC/dbtune.log" 2>&1 &
    echo $! > "$SVC/dbtune.pid"
  fi
  wait_http "$BBOPLACE_BASE_URL/health"
  wait_http "$AGENTBBO_HTTP_SURROGATE_BASE_URL/health"
  echo "services up: placement=$BBOPLACE_BASE_URL dbtune=$AGENTBBO_HTTP_SURROGATE_BASE_URL (logs in $SVC)"
}

stop() {
  for s in placement dbtune; do
    if alive "$s"; then pid="$(cat "$SVC/$s.pid")"; kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" || true; fi
    rm -f "$SVC/$s.pid"
  done
  echo "services stopped"
}

status() { for s in placement dbtune; do if alive "$s"; then echo "$s up"; else echo "$s down"; fi; done; }

"${1:-status}"

#!/usr/bin/env bash
# Run the five frozen AgenticBBO-Bench frontier cases (official seed 2, T0 tools, full
# information, Codex harness in the agent image) against one model profile, then score them.
# Each case runs in its own process (bbo/experiments/transport.py: one trajectory per process).
#
#   export BBO_MODEL_API_KEY=...            # the profile's api_key_env; any non-empty value for an unauthenticated vLLM
#   bash run_frontier.sh PROFILE.json OUT_ROOT [--resume]
#
# The endpoint in PROFILE.json (api_base) must be reachable from this host; the agent
# container itself has no network and reaches the model only through the host gateway.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
source "$SCRIPT_DIR/env.sh"
profile="$(readlink -f "$1")"; out_root="$2"; shift 2
extra=("$@")
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out_root"
# Frontier order as listed in bbo/experiments/assets/frontier.json.
CASES=(hpo_bayesmark_digits_mlp_sgd knob_http_surrogate_sysbench_all guacamol_median1_smiles_demo bbob_f15_d10 bboplace_bigblue1_n32)
bash "$SCRIPT_DIR/start_services.sh" start
trap 'bash "$SCRIPT_DIR/start_services.sh" stop' EXIT
cd "$out_root"
for task in "${CASES[@]}"; do
  echo "=== $task seed 2"
  python -m bbo.frontier.run --task "$task" --seed 2 --model-profile "$profile" \
    --output "$out_root/${task}__s2" "${extra[@]}" || echo "case $task exited with $?"
done
for task in "${CASES[@]}"; do
  if [ -f "$out_root/${task}__s2/summary.json" ]; then
    bash "$SCRIPT_DIR/score_frontier.sh" "$out_root/${task}__s2" "$task" > "$out_root/${task}__s2/score.json"
    python - "$out_root/${task}__s2/score.json" "$task" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["result"]
print(f"{sys.argv[2]}: composite={r['composite_score']:.4f} anytime={r['anytime_score']:.4f} final={r['final_score']:.4f} final_loss={r['final_loss']}")
PY
  else
    echo "$task: incomplete (no summary.json)"
  fi
done

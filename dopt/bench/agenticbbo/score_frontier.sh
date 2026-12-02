#!/usr/bin/env bash
# Score one frontier run directory with the repository's official scorer (bbo-score =
# bbo.experiments.report, version rsi_unified_exponential_v2_20260923).
# References are the frozen frontier-panel rows of bbo/experiments/assets/anchor_inventory.csv
# (panel=frontier, method="GP reference", seed 2). That CSV stores b, r, u in quality
# orientation (higher is better); bbo-score takes losses in the run's own metric orientation:
#   minimize metric: loss = value          -> gp_loss = -r, upper_loss = -u
#   maximize metric: loss = -value         -> gp_loss = -(quality r) in that same orientation
# HPO rows store quality as -(1 - accuracy); with --direction maximize the matched
# GP reference is therefore -(1 - 0.03340834301200157) = -0.9665916569879984 (docs/scoring.md:
# an additive shift is allowed when the GP reference receives the same shift).
# Usage: score_frontier.sh RUN_DIR TASK [--carry-forward]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
source "$SCRIPT_DIR/env.sh"
run="$1"; task="$2"; shift 2
case "$task" in
  hpo_bayesmark_digits_mlp_sgd)     args=(--family HPO      --metric accuracy     --direction maximize --initial 5  --budget 25  --gp-loss -0.9665916569879984) ;;
  knob_http_surrogate_sysbench_all) args=(--family DBTune   --metric throughput   --direction maximize --initial 50 --budget 200 --gp-loss -540.8678740621101) ;;
  guacamol_median1_smiles_demo)     args=(--family GuacaMol --metric median1_loss --direction minimize --initial 50 --budget 200 --upper-loss 0.42) ;;
  bbob_f15_d10)                     args=(--family BBOB     --metric value        --direction minimize --initial 20 --budget 100 --gp-loss 67.25188900955797 --upper-loss -48.22) ;;
  bboplace_bigblue1_n32)            args=(--family BBOPlace --metric hpwl         --direction minimize --initial 50 --budget 200 --gp-loss 335505.17857143056) ;;
  *) echo "not a frontier task: $task" >&2; exit 2 ;;
esac
bbo-score "$run/trials.jsonl" "${args[@]}" "$@"

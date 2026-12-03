#!/bin/bash
# One CircuitOp turn without a model: reset standard/test_iid row 0 and feed a hand-written reply (three <action> edits
# in one response) through the evaluator's projection and env.step; every ngspice call is logged by ngspice_logged.sh.
set -euo pipefail
S=${SLIC_STORE:-/trace/scratch/biosimmlab/wxu2/dopt_bench}
D=$S/scripts/slic
OUT=$S/runs/slic/one_sample/standard_iid_0_turn1
rm -rf "$OUT"; mkdir -p "$OUT"
export SLIC_REPO=$S/repo/slic-agent PATH=$S/envs/slic/bin:$PATH PYTHONNOUSERSITE=1
export NGSPICE_BIN=$D/ngspice_logged.sh NGSPICE_REAL=$S/envs/slic/bin/ngspice NGSPICE_CALL_LOG=$OUT/ngspice_calls.log
unset PYTHONPATH PYTHONHOME CIRCUITOP_DISABLE_THINKING
cd "$SLIC_REPO"
python "$D/one_sample.py" --tasks data/standard/test_iid.parquet --index 0 --tech-node 65nm --out "$OUT" \
    --response-file "$D/turn1_response_iid0.txt"
echo "== ngspice calls (reset + turn 1):"
cat "$OUT/ngspice_calls.log"
echo RUN_OK

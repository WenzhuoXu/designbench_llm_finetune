#!/bin/bash
# B1 dependency for /project/community/wxu2/envs/verl (veRL 4f8f090a, torch 2.13, vLLM 0.29,
# transformers 5.12.1, fla 0.5.2, tensordict 0.10.0). Run once on the Orchard LOGIN node (needs PyPI).
#   bash scripts/install_deps.sh
# Adds, without changing any installed distribution:
#   TransferQueue==0.1.11   veRL V1 imports transfer_queue (trainer_base.py:30, agent_loop_tq.py:25);
#                           pyproject verl-core asks >=0.1.11 and requirements.txt pins ==0.1.11 at the commit
# The harness (render, solves, reward) does not run in this env: dopt_rl/harness_worker.py runs under the
# solver bundle's python ($DOPT_PYTHON), the stack measurement uses, so nothing of the harness is installed here.
# Every installed distribution is pinned through a constraints file (pip list --format=freeze), so pip can
# only add packages; a resolution that needs a different version of an installed package fails instead.
# Exit codes: 0 ok (or already present), 2 env missing, 4 pip failed,
#             5 an installed package changed version (should not happen with constraints), 6 import check failed.
set -uo pipefail
W=/project/community/wxu2
VENV=${VENV:-$W/envs/verl}
PY=$VENV/bin/python
TQ_SPEC=${TQ_SPEC:-TransferQueue==0.1.11}
LOGD=$W/dopt_b1/logs
mkdir -p $LOGD $W/cache/pip
LOG=$LOGD/install_deps.$(date +%Y%m%d_%H%M%S).log
export PIP_CACHE_DIR=$W/cache/pip PYTHONNOUSERSITE=1
log() { echo "$(date '+%F %T') [deps] $*" | tee -a $LOG; }
[ -x $PY ] || { log "ABORT: $PY missing"; exit 2; }

want=()
if $PY -c "import transfer_queue, importlib.metadata as m; from packaging.version import Version as V; \
           import sys; sys.exit(0 if V(m.version('TransferQueue')) >= V('0.1.11') else 1)" 2>/dev/null; then
  log "TransferQueue present: $($PY -c "import importlib.metadata as m; print(m.version('TransferQueue'))")"
else
  want+=("$TQ_SPEC")
fi
if [ ${#want[@]} -eq 0 ]; then log "nothing to install"; exit 0; fi

T=$(mktemp -d)
$PY -m pip list --format=freeze 2>/dev/null | sort > $T/before.txt
# constraints = every installed distribution at its version, except the one being added
grep -E '^[A-Za-z0-9_.-]+==' $T/before.txt | grep -viE '^(transferqueue|transfer[-_]queue)==' > $T/constraints.txt
log "installing ${want[*]} with $(wc -l < $T/constraints.txt) installed distributions pinned"
$PY -m pip install --no-input -c $T/constraints.txt "${want[@]}" >> $LOG 2>&1 || { log "pip failed (see $LOG)"; exit 4; }
$PY -m pip list --format=freeze 2>/dev/null | sort > $T/after.txt

$PY - $T/before.txt $T/after.txt <<'EOF' | tee -a $LOG
import sys
def read(p):
    out = {}
    for l in open(p):
        if "==" in l:
            n, v = l.strip().split("==", 1)
            out[n.lower().replace("_", "-")] = v
    return out
b, a = read(sys.argv[1]), read(sys.argv[2])
changed = {n: (b[n], a[n]) for n in b if n in a and a[n] != b[n]}
removed = sorted(n for n in b if n not in a)
added = {n: a[n] for n in a if n not in b}
print("added:", added)
print("changed:", changed)
print("removed:", removed)
sys.exit(5 if (changed or removed) else 0)
EOF
rc=${PIPESTATUS[0]}
[ $rc -eq 0 ] || { log "ABORT: installed packages changed (rc $rc); see $LOG"; exit 5; }
$PY -c "import transfer_queue; from transfer_queue import KVBatchMeta; print('imports ok')" >> $LOG 2>&1 \
  || { log "import check failed (see $LOG)"; exit 6; }
log "done: ${want[*]}"

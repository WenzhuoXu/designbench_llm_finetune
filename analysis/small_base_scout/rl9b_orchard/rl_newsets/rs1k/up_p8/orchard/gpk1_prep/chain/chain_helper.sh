#!/bin/bash
# chain_helper.sh: starts chain_env.py under the solver bundle's python (stdin / stdout = the JSON lines of chain_gen.py), with the
# value code of impl_gpk1h (dopt_rl.sgo_value, t4val, fin_worker) on the chain build's own finish cache.
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; I=$R9/impl_gpk1h; SOLV=$W/dopt/solvers
HERE=$(cd "$(dirname "$0")" && pwd)
export DOPT_CODE=$H; source $SOLV/env.sh >&2; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh >&2
export PYTHONPATH=$H:$I PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DOPT_SGO_BC_DIR=$R9/cbd1_s1/code DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site
export DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json
export DOPT_T4D1_FIN_PYTHON=$SOLV/bin/python_pinned DOPT_T4D1_FIN_CACHE=${CHAIN_FIN_CACHE:-$R9/gpk1_build/chain1/cache/fin_t4}
export T4I_EDGES=$(/usr/bin/python3 -c "import json; print(','.join(repr(x) for x in json.load(open('$R9/gpk1_build/bridge4/render.jsonl.report.json'))['fold_tertile_edges']['T4']))")
exec $SOLV/bin/python_pinned $HERE/${CHAIN_PROG:-chain_env.py} "${@:-$R9/merged_fcr1g17}" ${CHAIN_ARGS-${CHAIN_WORKERS:-13}}

# T1pub collection, shared environment (sourced): j3543's harness copy, solver stack and settings.
W=/home/wxu/dopt_9b; T=$W/t1pub; C=$T/coll; H=$T/repo; SOLV=/storage/wxu/dopt/solvers
M9=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
M27=/storage/wxu/lab27/m27; ADP=$W/lab27s4/final; PYV=/storage/wenwenw/envs/vllm_drc/bin/python
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H DOPT_PYTHON=$DOPT_PY DOPT_AGFEAS=$T/stack/agfeas AGF_TMP=$C/tmp/agf
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=$C/tmp
mkdir -p $C/tmp/agf $C/logs
HPY=$DOPT_PY

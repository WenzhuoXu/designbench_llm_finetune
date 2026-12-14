# flash_x2 v1 (T1pub states beyond order 7236, stronger-model units through OpenRouter): shared environment (sourced).
# Harness = drc /home/wxu/dopt_9b/t1pub/repo (same md5 over its 163 files, checked 12-14); solver of record = trace's own
# agfeas_20261211 + ngspice 44.2 (the T1pub env's default path, DOPT_AGFEAS unset).
S=/trace/scratch/biosimmlab/wxu2/dopt; W=$S/flash_x2; V=$W/v1; H=$W/harness/repo
PY=$S/envs/harness/bin/python
M9=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
TRAIN0942=$S/data/families/t1pub_v1/train.jsonl          # md5 09e6aa46 (the s_P file of t1c_yield.py prep)
RC="$HOME/bin/rclone --contimeout 20s --timeout 300s --retries 5"
D=gdrive:dopt_backup/lab27
USAGE0=79.268885563      # key usage (USD) read from /api/v1/key at 12-14 10:58, before this task's first call
CAP=20.0                 # USD of new usage for this task (owner), pilot and dry check included
LEDGER=$W/ledger.tsv     # one ledger for the whole task
unset DOPT_AGFEAS
export PYTHONPATH=$H:$V:$W DOPT_CODE=$H
export HF_HOME=$S/hf/home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 \
  PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XDG_CACHE_HOME=$S/cache/xdg
export AGF_TMP=/tmp/agf_${USER}_${SLURM_JOB_ID:-login}
mkdir -p $AGF_TMP $W/logs

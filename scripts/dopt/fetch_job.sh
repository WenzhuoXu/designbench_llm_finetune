#!/bin/bash
#SBATCH -p preempt
#SBATCH -A ccm
#SBATCH --qos=preempt_qos
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# W1 ingest download job (spec_v1 §9: CPU job on Orchard). Usage: sbatch -J <name> -o <log> fetch_job.sh SOURCE [...]
# Resumable: a requeued job continues partial downloads and skips finished sources.
set -uo pipefail
ROOT=/project/community/wxu2/dopt
echo "=== $(date -Is) host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} sources: $*"
if ! curl -sS -o /dev/null --max-time 30 https://zenodo.org/; then
    echo "NO_NETWORK on $(hostname)"; exit 4
fi
if [ "${MAKE_ENV:-0}" = 1 ] && [ ! -x $ROOT/envs/ingest/bin/python ]; then
    python3 -m venv $ROOT/envs/ingest && \
    $ROOT/envs/ingest/bin/pip install -q pandas pyarrow numpy > $ROOT/envs/ingest.pip.log 2>&1
    $ROOT/envs/ingest/bin/python -c 'import pandas, pyarrow, numpy; print("env ok", pandas.__version__, pyarrow.__version__, numpy.__version__)'
fi
python3 $ROOT/repo/fetch_sources.py --root $ROOT --threads ${THREADS:-3} "$@"
rc=$?
echo "=== $(date -Is) exit $rc"
exit $rc

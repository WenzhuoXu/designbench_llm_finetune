#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 64
#SBATCH --mem=128G
#SBATCH -t 1-12:00:00
#SBATCH -J dopt_9bpool_colab
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_sft9b/logs/job_%j.out
# 9B train-pool episodes with the model on the owner's Colab GPU (owner 12-05 ~23:40 via the coordinator: generate the
# prefixes while drc runs the round-3 held-out evaluation; discarded if round 3 fails it). The role of
# trainpool_9b_orchard.sh, with the vLLM server on Colab (colab/colab_side.py) and this CPU job as the client.
#   sbatch --qos=normal --begin=<time> scripts/trainpool_9b_colab_trace.sh   (pass --qos=normal explicitly)
# Policy: Qwen3.5-9B c2022362 + round-3 final adapter, merged on Colab with merge_sft_adapter.py (the script of Orchard
# job 181645); the merged dir's SHA1SUMS is saved beside the episodes for comparison with Orchard's merged_run3.
# Settings: those of trainpool_9b_orchard.sh = the 9B heldout measurement (format v2, B 40, think 8,000 force-closed,
# answer cap 1,024, k_recent 3, T 1.0 / top-p .95 / top-k 20 / presence 1.5, max-model-len 131072), harness 55159df,
# trace numerics (the environment build_pool.sh replays in). Problems: the 200 v4 train problems, seed 0, T4 T1 T3 T2.
# Steps: wait for READY (drc j3058) -> fetch + sha1-check the adapter -> Colab: pair, upload, merge, serve -> client
# (resumable; re-run on endpoint loss) -> Colab shutdown -> verify + score -> Drive -> pool build (build_pool_9b_trace.sh,
# FETCH=0) -> pool_v1_9b on Drive for b1_stage_9b.sh.
# Exit codes: 0 pool built, 2 inputs, 3 harness, 4 Colab endpoint not serving, 8 episodes unfinished, 9 pool build failed.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
H=$C/harness
PY=$S/envs/harness/bin/python
TOK=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
V4=$S/data/families/v4
OUT=$S/runs/v4_train_sft9b
AD=$OUT/adapter/final
SRC=gdrive:dopt_backup/drc/home/dopt_9b/run3
RC=${RCLONE:-$HOME/bin/rclone}
CTL="$PY -I $C/colab/colab_ctl.py"
CONC=${CONC:-110}                 # in-flight episodes; quick tunnels cap in-flight requests at 200
FAMS="T4 T1 T3 T2"                # slowest solver families first
METHOD=cs3_qwen35_9b_merged
DREL=trace/scratch/dopt/runs/v4_train_sft9b
mkdir -p $OUT/logs $OUT/state $OUT/episodes $S/tmp
LOG=$OUT/LOG.txt
log() { echo "=== $(date '+%F %T') $*" | tee -a $LOG; }
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$H
export LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}   # as build_pool.sh (replay env)
export DOPT_PYTHON=$PY                                                            # as build_pool.sh
export DOPT_ENDPOINT_FILE=$HOME/.colab_vllm                                       # key read by dopt/llm.py, never on a command line
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
[ "$(cat $H/COMMIT 2>/dev/null)" = 55159df ] || { log "ABORT: $H is not commit 55159df"; exit 3; }
[ -f $TOK/config.json ] || { log "ABORT: tokenizer snapshot $TOK missing"; exit 2; }
$PY -c 'import skfem' 2>/dev/null || $S/envs/harness/bin/pip install -q scikit-fem==12.0.2
cd $H
log "start on $(hostname) job ${SLURM_JOB_ID:-x}, $(nproc) cpus"

# ---- READY (drc j3058 writes it after copying run3/final to Drive) and the adapter
waited=0
until WANT=$($RC cat $SRC/READY --contimeout 30s --timeout 120s 2>/dev/null) && [ ${#WANT} -ge 40 ]; do
  [ $waited -ge 600 ] && { log "ABORT: $SRC/READY missing after $waited min"; exit 2; }
  sleep 300; waited=$((waited + 5))
done
WANT=${WANT:0:40}
if [ "$(sha1sum < $AD/adapter_model.safetensors 2>/dev/null | cut -d' ' -f1)" != "$WANT" ]; then
  rm -rf $AD; mkdir -p $AD
  $RC copy $SRC/final $AD --contimeout 30s --timeout 300s --retries 5 || { log "ABORT: fetch of $SRC/final failed"; exit 2; }
fi
GOT=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { log "ABORT: adapter sha1 $GOT != READY $WANT"; exit 2; }
ASHA=${GOT:0:12}
log "READY after $waited min; adapter $AD sha1 $GOT"

# ---- problems and one solver check per family (as trainpool_9b_orchard.sh)
if [ ! -s $OUT/problems_train.jsonl ]; then
  : > $OUT/problems_train.jsonl.tmp
  for F in $FAMS; do
    [ -s $V4/$F/train.jsonl ] || { log "ABORT: $V4/$F/train.jsonl missing"; exit 2; }
    cat $V4/$F/train.jsonl >> $OUT/problems_train.jsonl.tmp
  done
  mv $OUT/problems_train.jsonl.tmp $OUT/problems_train.jsonl
fi
for F in $FAMS; do
  if [ ! -f $OUT/state/$F.checked ]; then
    $PY -m dopt.solver_check $V4/$F/train.jsonl --per source --n 1 --out $OUT/state/$F.check.json > $OUT/logs/$F.check.log 2>&1 \
      || { log "ABORT: $F solver check failed on $(hostname) ($OUT/logs/$F.check.log)"; exit 2; }
    touch $OUT/state/$F.checked
  fi
done
N=$(wc -l < $OUT/problems_train.jsonl)
done_n() { ls $OUT/episodes/$METHOD/*.jsonl 2>/dev/null | wc -l; }

# ---- background: Colab status every 10 min, episodes to Drive every 20 min
( while true; do echo "$(date '+%F %T') $($CTL status 2>&1 | tail -1)" >> $OUT/logs/colab_status.log; sleep 600; done ) &
SP=$!
( while true; do sleep 1200
    $RC copy $OUT/episodes gdrive:dopt_backup/$DREL/episodes --include '*.jsonl' --contimeout 20s --timeout 300s >> $OUT/logs/relay.log 2>&1 \
      && echo "$(date '+%F %T') relayed $(done_n)" >> $OUT/logs/relay.log
  done ) &
RP=$!
trap 'kill $SP $RP 2>/dev/null' EXIT

# ---- generation: (re)connect, then the client; finished episodes are skipped, partial ones resume
TRY=0
while [ $(done_n) -lt $N ] && [ $TRY -lt 40 ]; do
  TRY=$((TRY + 1))
  $CTL ensure --adapter $AD --merge-script $C/scripts/merge_sft_adapter.py --want-sha1 $WANT --wait-min 180 \
      --sums-out $OUT/merged_run3.colab.SHA1SUMS >> $OUT/logs/ctl.log 2>&1
  E=$?
  if [ $E -ne 0 ]; then
    log "endpoint not serving (ensure rc $E, try $TRY): $(tail -1 $OUT/logs/ctl.log | cut -c1-400)"
    [ $E -eq 4 ] && break
    sleep 300; continue
  fi
  URL=$(sed -n 1p $HOME/.colab_vllm)
  log "client try $TRY: $(done_n)/$N finished; $URL; $(tail -1 $OUT/logs/ctl.log | cut -c1-400)"
  $PY -m dopt.cli llm --problems $OUT/problems_train.jsonl --base-url "$URL/v1" --model base \
    --tokenizer $TOK --method $METHOD --actor-id "Qwen/Qwen3.5-9B@c2022362+run3@$ASHA(merged)" \
    --checkpoint "Colab merge of run3/final sha1 $ASHA onto c2022362 (merge_sft_adapter.py; SHA1SUMS in $OUT)" \
    --seeds 1 --concurrency $CONC --think-budget 8000 --answer-cap 1024 --max-model-len 131072 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --no-token-ids --out $OUT/episodes \
    >> $OUT/logs/client.log 2>&1
  log "client try $TRY exit $?: $(done_n)/$N finished"
done
$CTL shutdown >> $OUT/logs/ctl.log 2>&1 && log "Colab runtime shutdown requested" || log "Colab shutdown call failed: $(tail -1 $OUT/logs/ctl.log)"
n=$(done_n)
[ $n -ge $N ] || { log "unfinished: $n of $N"; $RC copy $OUT/episodes gdrive:dopt_backup/$DREL/episodes --include '*.jsonl' >> $OUT/logs/relay.log 2>&1; exit 8; }

# ---- verify + score (as trainpool_9b_orchard.sh), Drive, pool build
$PY -m dopt.cli verify --episodes $OUT/episodes --problems $OUT/problems_train.jsonl --workers 48 \
  --out $OUT/verify.json > $OUT/logs/verify.log 2>&1
$PY -m dopt.cli score --episodes $OUT/episodes --out $OUT/score.json >> $OUT/logs/verify.log 2>&1
log "verify: $(head -c 300 $OUT/verify.json | tr -d '\n')"
$RC copy $OUT gdrive:dopt_backup/$DREL --exclude '*.partial' --exclude 'adapter/**' --contimeout 20s --timeout 300s \
  >> $OUT/logs/relay.log 2>&1 && log "episodes, verify, score relayed to gdrive:dopt_backup/$DREL"
touch $OUT/DONE
FETCH=0 bash $C/scripts/build_pool_9b_trace.sh > $OUT/logs/pool_build.log 2>&1
PRC=$?
log "pool build exit $PRC: $(tail -3 $OUT/logs/pool_build.log | tr '\n' ' ' | cut -c1-500)"
[ $PRC -eq 0 ] || exit 9
log "pool_v1_9b: $(wc -l < $S/b1/pool_v1_9b/pool.jsonl) prefixes; report $S/b1/pool_v1_9b/pool_report.json"
exit 0

#!/bin/bash
# 9B line (prepared 2026-12-05, not run). The 9B RL start policy (the merged SFT dir) on the 200 v4 TRAIN problems
# (50 per family, seed 0) on Orchard, 4 x H100.
#
# Role: the source of the 9B prefix pool (pool_v1_9b). It gives the initial states plus the policy's own prefixes, the
# role the base-27B train episodes had for pool_v1.
#
# Layout: four TP1 vLLM servers, one per GPU, serving the merged dir (scripts/merge_sft_adapter.py; no LoRA at serving
# time). One client dispatches each decision to the least-loaded server, sticky within a margin (dopt/llm.py LLMActor,
# comma-separated --base-url).
#
# Settings are those of the 9B heldout measurement (dopt9b_measure.sh): format v2, B 40, thinking force-closed at
# 8,000, answer cap 1,024, max-model-len 131072, T 1.0 / top-p .95 / top-k 20 / presence 1.5. Harness: commit 55159df's
# dopt, the files of drc repo_meas, which generated and measured every 9B episode so far.
#
# Run it inside the 4-GPU allocation, as a chain stage (bash) or under sbatch with the B1 allocation's header.
# Decisions are checkpointed, so a restart resumes partial episodes.
# Output: $OUT/episodes/<METHOD>/<pid>__s0.jsonl, $OUT/verify.json, $OUT/score.json, then a Drive copy at
# gdrive:dopt_backup/$REL for the trace pool build (scripts/build_pool_9b_trace.sh).
# Exit codes: 0 all 200 finished, 2 inputs, 3 harness, 7 vLLM, 8 episodes unfinished after 3 client tries.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
B=$W/dopt/solvers
H=${DOPT_HARNESS:-$R9/harness}
IN=$W/dopt/data/families/v4
VPY=$W/envs/kshot/bin/python                    # vLLM 0.29.0, the env of the Orchard measurement / train-base stages
MODEL=${MODEL:-$R9/merged_run3}
OUT=${OUT:-$R9/trainpool}
CONC=${CONC:-}                                   # default 50 per server (set below from the GPUs visible)
MAX_SEQS=${MAX_SEQS:-64}                        # per server; KV at 0.90 of 80 GB ~ 1.5 M tokens ~ 60 sequences at ~23k
FAMS="T4 T1 T3 T2"                              # slowest solver families first (as drc dopt9b_trainpool.sh)
REL=${REL:-orchard/project/dopt_b1_9b/trainpool}  # Drive relay (build_pool_9b_trace.sh SRC reads <REL>/episodes)
RC=${RCLONE:-rclone}
log() { echo "=== $(date '+%F %T') $*" | tee -a $OUT/LOG.txt; }
mkdir -p $OUT/logs $OUT/state $OUT/episodes
# 12-06: start weights not merged yet (e.g. the round-2 fallback): ADAPTER_SRC = Drive dir of <run>/final; it is fetched to
# $R9/adapters/<run>/final, sha1-logged, and merged into $MODEL with scripts/merge_sft_adapter.py (as job 181645 does)
if [ ! -s $MODEL/MERGE.json ] && [ -n "${ADAPTER_SRC:-}" ]; then
  RUNN=$(basename $(dirname $ADAPTER_SRC)); AD=$R9/adapters/$RUNN/final
  mkdir -p $AD
  $RC copy $ADAPTER_SRC $AD --contimeout 30s --timeout 300s --retries 5 >> $OUT/logs/fetch.log 2>&1 \
    || { log "ABORT: fetch of $ADAPTER_SRC failed"; exit 2; }
  log "adapter $AD sha1 $(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1); merging into $MODEL"
  SNAP=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
  $VPY -I $R9/scripts/merge_sft_adapter.py --base $SNAP --adapter $AD --out $MODEL >> $OUT/logs/merge.log 2>&1 \
    || { log "ABORT: merge into $MODEL failed ($OUT/logs/merge.log)"; exit 2; }
  (cd $MODEL && find . -type f | sort | xargs sha1sum) > $MODEL.SHA1SUMS
  log "merged $MODEL (sha1 of SHA1SUMS $(sha1sum < $MODEL.SHA1SUMS | cut -c1-12))"
fi
[ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: $H lacks dopt/FORMAT_V2"; exit 3; }
[ "$(cat $H/COMMIT 2>/dev/null)" = 55159df ] || log "note: harness $H COMMIT is '$(cat $H/COMMIT 2>/dev/null)', not 55159df"
[ -f $B/env.sh ] || { log "ABORT: solver bundle $B missing"; exit 2; }
# 12-06 hand-over from the Colab head start (trainpool_9b_colab_trace.sh, README section 5):
#   MODEL_SRC  Drive dir of the merged weights the Colab episodes were generated with (copied here once into $MODEL and
#              checked against MODEL_SUMS_SRC, the SHA1SUMS of that merge), so the resumed episodes continue on the
#              same weights by sha1.
#   HANDOVER_SRC  Drive dir of the Colab episodes: finished ones are skipped, <episode>.jsonl.partial checkpoints
#              resume at their last decision (dopt/cli.py cmd_llm, solver results from the log), failed ones rerun.
if [ -n "${MODEL_SRC:-}" ] && [ ! -f $MODEL/.sums_ok ]; then
  mkdir -p $MODEL
  $RC copy $MODEL_SRC $MODEL --exclude '.complete' --contimeout 30s --timeout 600s --retries 5 >> $OUT/logs/fetch.log 2>&1 \
    && $RC copyto ${MODEL_SUMS_SRC:?MODEL_SUMS_SRC unset} $OUT/state/model.SHA1SUMS >> $OUT/logs/fetch.log 2>&1 \
    || { log "ABORT: fetch of $MODEL_SRC failed"; exit 2; }
  (cd $MODEL && sha1sum -c --quiet $OUT/state/model.SHA1SUMS) >> $OUT/logs/fetch.log 2>&1 \
    || { log "ABORT: $MODEL does not match $MODEL_SUMS_SRC"; exit 2; }
  touch $MODEL/.sums_ok
  log "model $MODEL from $MODEL_SRC: SHA1SUMS ok ($(wc -l < $OUT/state/model.SHA1SUMS) files, sha1 of SHA1SUMS $(sha1sum < $OUT/state/model.SHA1SUMS | cut -c1-12))"
fi
[ -s $MODEL/MERGE.json ] || { log "ABORT: $MODEL/MERGE.json missing (scripts/merge_sft_adapter.py)"; exit 2; }
if [ -n "${HANDOVER_SRC:-}" ] && [ ! -f $OUT/state/handover_fetched ]; then
  $RC copy $HANDOVER_SRC $OUT/episodes --include '*.jsonl' --include '*.partial' --contimeout 30s --timeout 600s --retries 5 \
    >> $OUT/logs/fetch.log 2>&1 || { log "ABORT: fetch of $HANDOVER_SRC failed"; exit 2; }
  touch $OUT/state/handover_fetched
  log "hand-over episodes from $HANDOVER_SRC: $(ls $OUT/episodes/*/*.jsonl 2>/dev/null | wc -l) episode files, $(ls $OUT/episodes/*/*.partial 2>/dev/null | wc -l) checkpoints"
fi
# finished = the harness's rule (dopt/cli.py _finished): last line a footer without "failed"; failed episodes are rerun
nfin() { $HPY -c "
import glob, json, os, sys
n = 0
for p in glob.glob(sys.argv[1] + '/*.jsonl'):
    try:
        with open(p, 'rb') as f:
            f.seek(max(0, os.path.getsize(p) - 65536)); last = f.read().decode(errors='replace').strip().splitlines()[-1]
        d = json.loads(last); n += d.get('type') == 'footer' and not d.get('failed')
    except Exception:
        pass
print(n)" $OUT/episodes/$METHOD; }
export DOPT_CODE=$H
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh     # pinned CPU dispatch (harness session 12-04): bitwise replay across hosts
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export TMPDIR=/tmp/dopt_9bpool_${SLURM_JOB_ID:-$$}
mkdir -p $TMPDIR $W/cache
cd $H

ADIR=$($HPY -c "import json; print(json.load(open('$MODEL/MERGE.json'))['adapter'])")
ASHA=$($HPY -c "import json; print(json.load(open('$MODEL/MERGE.json'))['adapter_sha1'][:12])")
RUNNAME=$(basename $(dirname $ADIR))
case $RUNNAME in run1e1c) M=cs1;; run2) M=cs2;; run3) M=cs3;; run3s*) M=cs3s${RUNNAME#run3s};; *) M=sft;; esac
METHOD=${METHOD:-${M}_qwen35_9b_merged}

# ---- one writer per episode dir (12-06): $OUT/RUNNING names the live run (Slurm job or pid). A second run refuses to
# start while that one is alive; a stale marker (its job gone) is replaced. $OUT/STOP asks the live run to stop at its
# next poll (<= 30 s): the client is stopped (per-decision checkpoints .partial keep every finished decision), the
# servers are stopped, RUNNING is removed, exit 75. A later run in the same $OUT resumes (finished skipped, partial
# resumed, failed rerun).
alive() {   # "<jobid|-> <host> <pid>" -> 0 if that run still exists
  local j h p; read j h p < $1 2>/dev/null || return 1
  if [ "$h" = "$(hostname)" ]; then kill -0 $p 2>/dev/null; return; fi        # same node: the process itself
  [ "$j" != "-" ] && squeue -h -j $j 2>/dev/null | grep -q .                     # other node: its Slurm job
}
if [ -s $OUT/RUNNING ] && alive $OUT/RUNNING; then
  log "ABORT: another train-pool run is alive in $OUT ($(cat $OUT/RUNNING)); touch $OUT/STOP to stop it first"; exit 2
fi
rm -f $OUT/STOP
echo "${SLURM_JOB_ID:--} $(hostname) $$" > $OUT/RUNNING

# ---- problems: the four v4 train files (T4, T1, T3, T2), one solver check per family on this node
if [ ! -s $OUT/problems_train.jsonl ]; then
  : > $OUT/problems_train.jsonl.tmp
  for F in $FAMS; do
    [ -s $IN/$F/train.jsonl ] || { log "ABORT: $IN/$F/train.jsonl missing"; rm -f $OUT/RUNNING; exit 2; }
    cat $IN/$F/train.jsonl >> $OUT/problems_train.jsonl.tmp
  done
  mv $OUT/problems_train.jsonl.tmp $OUT/problems_train.jsonl
fi
for F in $FAMS; do
  if [ ! -f $OUT/state/$F.checked ]; then
    $HPY -m dopt.solver_check $IN/$F/train.jsonl --per source --n 1 --out $OUT/state/$F.check.json > $OUT/logs/$F.check.log 2>&1 \
      || { log "ABORT: $F solver check failed on $(hostname) ($OUT/logs/$F.check.log)"; rm -f $OUT/RUNNING; exit 2; }
    touch $OUT/state/$F.checked
  fi
  log "$F: $IN/$F/train.jsonl ($(wc -l < $IN/$F/train.jsonl) problems, sha256 $(sha256sum < $IN/$F/train.jsonl | cut -c1-16)), solver check exact"
done

# ---- one TP1 server per allocated GPU (4 in the chain stage, 1 in the general-partition job)
NG=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NG" -ge 1 ] || { log "ABORT: no GPU visible"; rm -f $OUT/RUNNING; exit 7; }
port() { $HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
PORTS=(); SPS=(); CP=
for G in $(seq 0 $((NG - 1))); do
  P=$(port); PORTS+=($P)
  ( unset PYTHONPATH LD_LIBRARY_PATH NPY_DISABLE_CPU_FEATURES OPENBLAS_CORETYPE; export CUDA_VISIBLE_DEVICES=$G PATH=$(dirname $VPY):$PATH
    exec setsid $VPY -m vllm.entrypoints.openai.api_server \
      --model $MODEL --served-model-name base --host 127.0.0.1 --port $P --dtype bfloat16 --tensor-parallel-size 1 \
      --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $OUT/logs/vllm_$G.log 2>&1 &
  SPS+=($!)
done
cleanup() {
  [ -n "$CP" ] && { kill -TERM -- -$CP 2>/dev/null; sleep 5; kill -KILL -- -$CP 2>/dev/null; }
  for s in "${SPS[@]}"; do kill -TERM -- -$s 2>/dev/null; done; sleep 10; for s in "${SPS[@]}"; do kill -KILL -- -$s 2>/dev/null; done
  [ "$(cut -d' ' -f3 $OUT/RUNNING 2>/dev/null)" = "$$" ] && rm -f $OUT/RUNNING
}
trap cleanup EXIT
trap 'log "TERM: stopping the client and servers (checkpointed episodes resume on the next run)"; exit 143' TERM   # EXIT trap runs cleanup
T0=$(date +%s)
for P in "${PORTS[@]}"; do
  until curl -sf "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1; do
    for s in "${SPS[@]}"; do kill -0 $s 2>/dev/null || { log "ABORT: a vLLM server exited"; tail -30 $OUT/logs/vllm_*.log; exit 7; }; done
    [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
    [ -e $OUT/STOP ] && { log "STOP before generation"; exit 75; }
    sleep 10
  done
done
URLS=$(printf 'http://127.0.0.1:%s/v1,' "${PORTS[@]}"); URLS=${URLS%,}
log "$NG TP1 server(s) ready ($(( $(date +%s) - T0 )) s) on $(hostname): ports ${PORTS[*]}; $(grep -hE 'KV cache size' $OUT/logs/vllm_0.log | tail -1 | sed 's/.*\] //')"

# ---- episodes (up to 3 client tries; finished episodes are skipped, partial ones resume)
N=$(wc -l < $OUT/problems_train.jsonl)
CONC=${CONC:-$((50 * NG))}
log "train-pool episodes START: $N problems x seed 0, CONC $CONC, $NG GPU(s), max-num-seqs $MAX_SEQS per server, model $MODEL (adapter $ADIR sha1 $ASHA, merged), method $METHOD; $(nfin) already finished"
CRC=1
for TRY in 1 2 3; do
  setsid $HPY -m dopt.cli llm --problems $OUT/problems_train.jsonl --base-url "$URLS" --model base \
    --tokenizer $MODEL --method $METHOD --actor-id "Qwen/Qwen3.5-9B@c2022362+$RUNNAME@$ASHA(merged)" \
    --checkpoint "$MODEL (merged $ADIR sha1 $ASHA, r/alpha from MERGE.json)" --seeds 1 --concurrency $CONC \
    --think-budget 8000 --answer-cap 1024 --max-model-len 131072 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --no-token-ids --out $OUT/episodes \
    >> $OUT/logs/client.log 2>&1 &
  CP=$!
  while kill -0 $CP 2>/dev/null; do
    if [ -e $OUT/STOP ]; then
      log "STOP file: stopping the client at its last checkpointed decisions ($(nfin) of $N finished)"
      exit 75                                     # EXIT trap: client, servers, RUNNING
    fi
    sleep 30
  done
  wait $CP; CRC=$?; CP=
  n=$(nfin)
  log "client try $TRY exit $CRC: $n of $N finished episodes"
  [ $CRC -eq 0 ] && [ $n -ge $N ] && break
done
cleanup; trap - EXIT

$HPY -m dopt.cli verify --episodes $OUT/episodes --problems $OUT/problems_train.jsonl --workers 16 \
  --out $OUT/verify.json > $OUT/logs/verify.log 2>&1
$HPY -m dopt.cli score --episodes $OUT/episodes --out $OUT/score.json >> $OUT/logs/verify.log 2>&1
log "verify: $(head -c 160 $OUT/verify.json | tr -d '\n')"
n=$(nfin)
[ $n -ge $N ] && touch $OUT/DONE                  # before the relay: trace's pool watcher starts on <REL>/DONE
$RC copy $OUT gdrive:dopt_backup/$REL --exclude '*.partial' --exclude 'logs/vllm_*' --exclude 'RUNNING' -l --contimeout 20s --timeout 300s \
  >> $OUT/logs/relay.log 2>&1 && log "relayed to gdrive:dopt_backup/$REL" \
  || log "Drive relay from $(hostname) failed: run the same rclone copy on the login node"
[ $n -ge $N ] || { log "unfinished: $n of $N"; exit 8; }
log "trainpool_9b_orchard.sh done"
exit 0

#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh). hzn2 (coordinator 12-08 14:20, launch when ready): does an action from a stronger
# source keep its lead when cs3 continues? The hzn1 instrument (58_hzn1_9b.sh) on teacher states:
#   starts   100 decision states of the 200 seed-0 Flash teacher episodes on the v4 train problems (starts_hzn2.jsonl,
#            hzn2_draw.py: 25 per family, 17 improve / 8 repair, distinct problems, spread over call index, >= 10 calls left)
#   phase A  sibling 0 = the teacher's stored reply replayed (no model call); siblings 1-3 = cs3 replies as hzn1
#   phase B  each sibling's post-call state continued 3 times by cs3, 9 counted calls or to the budget end
# Servers, sampler, client shards, resume, exit codes: as 58_hzn1_9b.sh. Readout hzn2_readout.py -> $D/hzn2_readout.{md,json}.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
D=$R9/hzn2
B=$W/dopt/solvers
H=$R9/harness
VPY=$W/envs/kshot/bin/python                    # vLLM 0.29.0 (trainpool_9b_orchard.sh, the Orchard measurement env)
MODEL=$R9/merged_run3
POOL=$D/teacher_v4
STARTS=$D/starts_hzn2.jsonl
OUT=$D/run
V4=$W/dopt/data/families/v4
PROBS="$V4/T1/train.jsonl $V4/T2/train.jsonl $V4/T3/train.jsonl $V4/T4/train.jsonl $R9/hzn1/problems_r3add/T1/train_r3add.jsonl $R9/hzn1/problems_r3add/T2/train_r3add.jsonl $R9/hzn1/problems_r3add/T3/train_r3add.jsonl $R9/hzn1/problems_r3add/T4/train_r3add.jsonl"
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
DREL=orchard/project/dopt_b1_9b/hzn2
NSH=${NSH:-8}
CONC_TOTAL=${CONC_TOTAL:-200}                     # 50 per server, as trainpool_9b_orchard.sh
MAX_SEQS=${MAX_SEQS:-64}
N_TASKS=1600
RC=${RCLONE:-rclone}
mkdir -p $OUT/logs
log() { echo "=== $(date '+%F %T') [59_hzn2_9b] $*" | tee -a $OUT/LOG.txt; }
case "$(realpath -m $D)/" in $W/dopt_b1/*) log "ABORT: $D is inside the 27B run's dopt_b1"; exit 2 ;; esac

# ---- inputs
[ -s $MODEL/MERGE.json ] || { log "ABORT: $MODEL/MERGE.json missing"; exit 2; }
[ -f $H/dopt/FORMAT_V2 ] && [ "$(cat $H/COMMIT 2>/dev/null)" = 55159df ] || { log "ABORT: $H is not harness 55159df (format v2)"; exit 3; }
[ -f $B/env.sh ] || { log "ABORT: solver bundle $B missing"; exit 2; }
(cd $D && md5sum -c --quiet MD5SUMS) >> $OUT/logs/inputs.log 2>&1 || { log "ABORT: $D/MD5SUMS check failed"; exit 2; }
[ "$(sha1sum < $STARTS | cut -c1-8)" = STARTSHA ] || { log "ABORT: $STARTS is not the frozen draw (sha1 STARTSHA)"; exit 2; }
[ "$(ls $POOL/T1/*.jsonl $POOL/T2/*.jsonl $POOL/T3/*.jsonl $POOL/T4/*.jsonl 2>/dev/null | wc -l)" = 200 ] || { log "ABORT: $POOL does not hold the 200 seed-0 teacher episodes"; exit 2; }
for f in $PROBS; do [ -s $f ] || { log "ABORT: $f missing"; exit 2; }; done

export DOPT_CODE=$H
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export TMPDIR=/tmp/dopt_hzn2_${SLURM_JOB_ID:-$$}
mkdir -p $TMPDIR $W/cache
cd $H                                             # as trainpool_9b_orchard.sh: the harness runs from its checkout
ADIR=$($HPY -c "import json; print(json.load(open('$MODEL/MERGE.json'))['adapter'])")
ASHA=$($HPY -c "import json; print(json.load(open('$MODEL/MERGE.json'))['adapter_sha1'][:12])")
for F in T1 T2 T3 T4; do
  if [ ! -f $OUT/logs/$F.checked ]; then
    $HPY -m dopt.solver_check $V4/$F/train.jsonl --per source --n 1 --out $OUT/logs/$F.check.json > $OUT/logs/$F.check.log 2>&1 \
      || { log "ABORT: $F solver check failed on $(hostname) ($OUT/logs/$F.check.log)"; exit 2; }
    touch $OUT/logs/$F.checked
  fi
done

# ---- one writer (trainpool_9b_orchard.sh rule)
alive() { local j h p; read j h p < $1 2>/dev/null || return 1
  if [ "$h" = "$(hostname)" ]; then kill -0 $p 2>/dev/null; return; fi
  [ "$j" != "-" ] && squeue -h -j $j 2>/dev/null | grep -q .; }
if [ -s $OUT/RUNNING ] && alive $OUT/RUNNING; then log "ABORT: another hzn2 run is alive ($(cat $OUT/RUNNING))"; exit 2; fi
rm -f $OUT/STOP
echo "${SLURM_JOB_ID:--} $(hostname) $$" > $OUT/RUNNING
touch $OUT/.stage_start

# ---- servers
NG=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NG" -ge 1 ] || { log "ABORT: no GPU visible"; rm -f $OUT/RUNNING; exit 7; }
NCPU=${SLURM_CPUS_ON_NODE:-$(nproc)}
SLOTS=$(( (NCPU - 16) / NSH )); [ $SLOTS -ge 1 ] || SLOTS=1
port() { $HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
PORTS=(); SPS=(); CPS=()
for G in $(seq 0 $((NG - 1))); do
  P=$(port); PORTS+=($P)
  ( unset PYTHONPATH LD_LIBRARY_PATH NPY_DISABLE_CPU_FEATURES OPENBLAS_CORETYPE; export CUDA_VISIBLE_DEVICES=$G PATH=$(dirname $VPY):$PATH
    exec setsid $VPY -m vllm.entrypoints.openai.api_server \
      --model $MODEL --served-model-name base --host 127.0.0.1 --port $P --dtype bfloat16 --tensor-parallel-size 1 \
      --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs $MAX_SEQS --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $OUT/logs/vllm_$G.log 2>&1 &
  SPS+=($!)
done
stop_clients() { for c in "${CPS[@]}"; do kill -TERM -- -$c 2>/dev/null; done; sleep 5; for c in "${CPS[@]}"; do kill -KILL -- -$c 2>/dev/null; done; CPS=(); }
cleanup() {
  stop_clients
  for s in "${SPS[@]}"; do kill -TERM -- -$s 2>/dev/null; done; sleep 10; for s in "${SPS[@]}"; do kill -KILL -- -$s 2>/dev/null; done
  [ "$(cut -d' ' -f3 $OUT/RUNNING 2>/dev/null)" = "$$" ] && rm -f $OUT/RUNNING
}
trap cleanup EXIT
trap 'log "TERM: stopping (checkpointed continuations resume on the next run)"; exit 75' TERM INT
stop_due() { [ -e $OUT/STOP ] || { [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $OUT/.stage_start ]; }; }
T0=$(date +%s)
for P in "${PORTS[@]}"; do
  until curl -sf "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1; do
    for s in "${SPS[@]}"; do kill -0 $s 2>/dev/null || { log "ABORT: a vLLM server exited"; tail -30 $OUT/logs/vllm_*.log; exit 7; }; done
    [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
    stop_due && { log "stop before generation"; exit 75; }
    sleep 10
  done
done
URLS=$(printf 'http://127.0.0.1:%s/v1,' "${PORTS[@]}"); URLS=${URLS%,}
log "$NG TP1 server(s) ready ($(( $(date +%s) - T0 )) s) on $(hostname); model $MODEL (adapter $ADIR sha1 $ASHA, merged, no adapter at serving)"

nfin() { $HPY -c "
import glob, json, sys
n = 0
for p in glob.glob(sys.argv[1] + '/[AB]/*.meta'):
    try:
        m = json.load(open(p)); n += bool(m.get('end') or m.get('final_fail'))
    except Exception:
        pass
print(n)" $OUT; }

# ---- client: NSH shards, up to 3 tries (finished tasks skipped, partial ones resumed, failed ones rerun)
for TRY in 1 2 3; do
  log "client try $TRY: $NSH shards x $((CONC_TOTAL / NSH)) sessions, $SLOTS solver slots per shard; $(nfin) of $N_TASKS tasks finished"
  CPS=()
  for J in $(seq 0 $((NSH - 1))); do
    setsid $HPY $D/hzn2_collect.py --starts $STARTS --pool $POOL --out $OUT --base-url "$URLS" --model base \
      --tokenizer $MODEL --actor-id "Qwen/Qwen3.5-9B@c2022362+$(basename $(dirname $ADIR))@$ASHA(merged)" \
      --checkpoint "$MODEL (merged $ADIR sha1 $ASHA)" --shard $J --nshards $NSH --conc $((CONC_TOTAL / NSH)) \
      --solve-slots $SLOTS >> $OUT/logs/client_$J.log 2>&1 &
    CPS+=($!)
  done
  while :; do
    nrun=0; for c in "${CPS[@]}"; do kill -0 $c 2>/dev/null && nrun=$((nrun + 1)); done
    [ $nrun -eq 0 ] && break
    if stop_due; then log "stop requested (STOP file or chain USR1): $(nfin) of $N_TASKS finished; partial continuations kept"; exit 75; fi
    sleep 30
  done
  CPS=()
  n=$(nfin); log "client try $TRY ended: $n of $N_TASKS tasks finished ($(( ($(date +%s) - T0) / 60 )) min since server start)"
  [ $n -ge $N_TASKS ] && break
done
cleanup; trap - EXIT

# ---- readout (CPU) and Drive copy
(cd $D && PYTHONPATH=$H:$D $HPY $D/hzn2_readout.py --run $OUT --starts $STARTS $(for f in $PROBS; do printf -- '--problems %s ' $f; done) \
   --out $D/hzn2_readout) > $OUT/logs/readout.log 2>&1 && log "readout: $D/hzn2_readout.md" || log "readout failed ($OUT/logs/readout.log)"
n=$(nfin)
[ $n -ge $N_TASKS ] && touch $D/DONE
$RC copy $D gdrive:dopt_backup/$DREL --exclude 'teacher_v4/**' --exclude '*.partial' --exclude 'logs/vllm_*' --exclude 'RUNNING' \
  -l --contimeout 20s --timeout 300s >> $OUT/logs/relay.log 2>&1 && log "copied to gdrive:dopt_backup/$DREL" \
  || log "Drive copy from $(hostname) failed: run the same rclone copy on the login node"
[ $n -ge $N_TASKS ] || { log "unfinished: $n of $N_TASKS"; exit 8; }
log "59_hzn2_9b done"
exit 0

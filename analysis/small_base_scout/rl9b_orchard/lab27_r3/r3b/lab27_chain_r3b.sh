#!/bin/bash
# lab27 ROUND 3, second stage (coordinator 12-12 11:37): lab27_chain_r3.sh (md5 d50f264b) with three changes.
# (1) tag r3bchain. (2) HOME and every cache the servers, clients and solvers could write go to
#     /project/community/wxu2/cache/home_r3b (seeded once with copies of ~/.triton, ~/.nv/ComputeCache and
#     ~/.cache/flashinfer), so a full $HOME cannot stop a server. (3) the final unit counts go to $R3B_LEFT_FILE for
#     75_lab27r3b_9b.sh, which reruns this script while units remain and it made progress.
# Stage 74 ended at 11:25 when its vLLM servers failed to restart: OSError [Errno 122] Disk quota exceeded on their
# stdout log (vLLM suppress_stdout / logging write), the same error as sleep's at 11:2x in the stage log.
# lab27 ROUND 3 (coordinator 12-11 23:10 item 3; shared with drc, coordinator 12-12): lab27_chain_r2.sh with run3, states_lab27_r3.jsonl (lab27_draw_r3.py, T4 only, disjoint from rounds 1-2), tag r3chain, MD5SUMS_r3. Shared with drc as in round 2: order back to front (run3/ORDER_REVERSE), drc front to back; done markers through Drive (tools/sync_orchard_r3.sh, drc sync_drc_r3.sh). The round-2 comments below read run3 for run2.
# 12-12: states_lab27_r3.jsonl is the T4-only draw (lab27_draw_r3.py with families T4, 370 states; coordinator: the step-2 rows come from T4 states only). The T3+T4 draw is kept as states_lab27_r3_t3t4.jsonl.
# lab27 round 2 collection (coordinator order 12-11 17:10) on the dopt_sft chain job's four H100s, started by
# dopt_sft/stages/71_lab27r2_9b.sh after stage 70 (round 1) has ended. lab27_chain.sh (md5 631bfdab) with only these
# changes: run dir $L/run2, states $L/states_lab27_r2.jsonl (lab27_draw_r2.py: round 1's rule, disjoint from round 1),
# log tag r2chain<job>, input check MD5SUMS_r3. Same lab27_collect.py (2ed5d7ca), pool, harness 55159df, models,
# samplers, max-num-seqs, sessions and clients per server: 27B 2 samples, cs3 3 fresh samples + the stored episode,
# 6 counted calls per continuation.
# - units are claimed per file (O_EXCL) in run2/claims; run2/done is checked before every claim (drc's round-2 done
#   markers arrive there through tools/sync_orchard_r2.sh); a claim whose job has ended is taken over and its
#   per-decision checkpoint resumed; order back to front (run2/ORDER_REVERSE); drc works front to back.
# - run2/STOP: not started; clients stop claiming; the stage ends the collection at once (per-decision checkpoints kept).
# Slots: A = first two GPUs, B = last two; 27B TP2 (2 clients x 20 sessions) or merged_run3 TP1 x2 (2 clients x 25
# sessions each); start A g27, B cs3; a slot whose clients ended takes the other role if it has more units left than
# the slots already on it hold. A server that exits while its clients run is restarted with them (at most twice).
# Exit: 0 every client ended; 1 a client crashed and units are left; 75 TERM/INT (resumable); 2/3/7 abort before any unit.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
L=$R9/lab27
OUT=$L/run3
B=$W/dopt/solvers
H=$R9/harness
VPY=$W/envs/kshot/bin/python
POOL=$R9/pool_r3h_9b
STATES=$L/states_lab27_r3.jsonl
M27=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
M9=$R9/merged_run3
TAG=r3bchain${SLURM_JOB_ID:-$$}
log() { echo "=== $(date '+%F %T') [lab27r3 chain ${SLURM_JOB_ID:-}] $*"; }
[ -e $OUT/STOP ] && { log "STOP file present: not starting"; exit 0; }
[ -s $STATES ] || { log "ABORT: $STATES missing"; exit 2; }
[ "$(cat $H/COMMIT 2>/dev/null)" = 55159df ] || { log "ABORT: $H is not harness 55159df"; exit 3; }
mkdir -p $L/logs $OUT/checks
(cd $L && md5sum -c --quiet MD5SUMS_r3) >> $L/logs/inputs_$TAG.log 2>&1 \
  || { log "ABORT: $L/MD5SUMS_r3 check failed"; exit 2; }

export DOPT_CODE=$H
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 XDG_CACHE_HOME=$W/cache/xdg
export TMPDIR=/tmp/lab27_$TAG
mkdir -p $TMPDIR
REALHOME=$HOME; CH=$W/cache/home_r3b
if [ ! -e $CH/.seeded ]; then
  mkdir -p $CH/.cache $CH/.nv $CH/.config
  cp -r --preserve=timestamps $REALHOME/.triton $CH/ 2>/dev/null; cp -r --preserve=timestamps $REALHOME/.nv/ComputeCache $CH/.nv/ 2>/dev/null
  cp -r --preserve=timestamps $REALHOME/.cache/flashinfer $CH/.cache/ 2>/dev/null; touch $CH/.seeded
fi
export HOME=$CH TRITON_HOME=$CH TRITON_CACHE_DIR=$CH/.triton/cache CUDA_CACHE_PATH=$CH/.nv/ComputeCache \
  FLASHINFER_WORKSPACE_BASE=$CH TORCH_HOME=$CH/.cache/torch HF_HOME=$CH/.cache/huggingface \
  MPLCONFIGDIR=$CH/.config/matplotlib NUMBA_CACHE_DIR=$CH/.cache/numba VLLM_CONFIG_ROOT=$CH/.config/vllm
cd $H
HOST=$(hostname)
for F in T3 T4; do
  if [ ! -f $OUT/checks/$HOST.$F.ok ]; then
    $HPY -m dopt.solver_check $W/dopt/data/families/v4/$F/train.jsonl --per source --n 1 \
      --out $OUT/checks/$HOST.$F.json > $OUT/checks/$HOST.$F.log 2>&1 \
      || { log "ABORT: $F solver check failed on $HOST"; exit 2; }
    touch $OUT/checks/$HOST.$F.ok
  fi
done

left() {   # units without a done marker: "g27 cs3"
  $HPY -c '
import json, os, sys
out, st = sys.argv[1], sys.argv[2]
n = {"g27": 0, "cs3": 0}
for l in open(st, encoding="utf-8"):
    if not l.strip():
        continue
    e = json.loads(l)
    for r, js in (("g27", (0, 1)), ("cs3", (1, 2, 3))):
        if r == "cs3" and e.get("hzn1"):
            continue
        for j in js:
            if not os.path.exists(os.path.join(out, "done", e["sid"] + "__" + r + "_" + str(j) + ".json")):
                n[r] += 1
print(n["g27"], n["cs3"])' $OUT $STATES
}

IFS=, read -ra G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[ ${#G[@]} -ge 4 ] || { log "ABORT: ${#G[@]} GPU(s) visible (${CUDA_VISIBLE_DEVICES:-unset}), 4 needed"; exit 7; }
declare -A GP=([A]="${G[0]} ${G[1]}" [B]="${G[2]} ${G[3]}")
NCPU=${SLURM_CPUS_ON_NODE:-$(nproc)}
SLOTS=$(( (NCPU - 8) / 6 )); [ $SLOTS -ge 1 ] || SLOTS=1
CAP_g27=40; CAP_cs3=100                       # sessions one slot holds per role

declare -A SP PORT SRV CL ROLE NR ENDED
GRP=()
CRASH=0
cleanup() {
  for g in "${GRP[@]}"; do kill -TERM -- -$g 2>/dev/null; done; sleep 8
  for g in "${GRP[@]}"; do kill -KILL -- -$g 2>/dev/null; done
}
trap cleanup EXIT
trap 'log "TERM: stopping (checkpointed units resume in the next run)"; exit 75' TERM INT

gpus_free() {   # gpus_free IDX...: wait up to 5 min until each holds < 5 GB
  local k i m busy
  for k in $(seq 1 30); do
    busy=0
    for i in "$@"; do
      m=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9)
      [ -n "$m" ] && [ "$m" -ge 5000 ] && busy=1
    done
    [ $busy -eq 0 ] && return 0
    sleep 10
  done
  return 1
}

serve() {   # serve NAME MODEL TP GPUS MAX_SEQS
  local p
  p=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  ( unset PYTHONPATH LD_LIBRARY_PATH NPY_DISABLE_CPU_FEATURES OPENBLAS_CORETYPE
    export PATH=$(dirname $VPY):$PATH CUDA_VISIBLE_DEVICES=$4
    exec setsid $VPY -m vllm.entrypoints.openai.api_server \
      --model $2 --served-model-name base --host 127.0.0.1 --port $p --dtype bfloat16 --tensor-parallel-size $3 \
      --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs $5 --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) >> $L/logs/vllm_${1}_${TAG}.log 2>&1 &
  SP[$1]=$!; PORT[$1]=$p; GRP+=($!)
  log "server $1: $(basename $2) TP $3 on GPU(s) $4, port $p"
}

start_slot() {   # start_slot SLOT ROLE: start its server(s), no clients yet
  local s=$1 r=$2 g
  set -- ${GP[$s]}
  gpus_free $1 $2 || { log "slot $s: GPUs $1 $2 still hold >= 5 GB after 5 min"; return 1; }
  ROLE[$s]=$r; CL[$s]=""
  if [ $r = g27 ]; then
    serve ${s}_g27 $M27 2 $1,$2 48; SRV[$s]=${s}_g27
  else
    serve ${s}0_cs3 $M9 1 $1 64; serve ${s}1_cs3 $M9 1 $2 64; SRV[$s]="${s}0_cs3 ${s}1_cs3"
  fi
}

ready_slot() {   # wait until the slot's servers answer (1 h at most)
  local n T0=$(date +%s)
  for n in ${SRV[$1]}; do
    until curl -sf "http://127.0.0.1:${PORT[$n]}/v1/models" >/dev/null 2>&1; do
      kill -0 ${SP[$n]} 2>/dev/null || { log "server $n exited before ready: $(grep -ihE 'error' $L/logs/vllm_${n}_${TAG}.log | tail -2 | cut -c1-300)"; return 1; }
      [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "server $n not ready in 1 h"; return 1; }
      sleep 10
    done
  done
  log "slot $1 ready (${SRV[$1]}; $(( $(date +%s) - T0 )) s)"
}

clients_slot() {   # two lab27_collect.py clients per server of the slot
  local s=$1 r=${ROLE[$1]} n J model conc actor ckpt extra
  if [ $r = g27 ]; then
    model=$M27; conc=40; actor="Qwen/Qwen3.8-27B@1d4bf0f2"; ckpt="base (no adapter)"; extra="--ref-tokenizer $M9"
  else
    model=$M9; conc=50; actor="Qwen/Qwen3.5-9B@c2022362+run3@072eadbc1d5d(merged)"
    ckpt="$M9 (merge of adapters/run3/final sha1 072eadbc1d5d)"; extra=""
  fi
  for n in ${SRV[$s]}; do
    for J in 0 1; do
      setsid $HPY $L/lab27_collect.py --states $STATES --pool $POOL --out $OUT --role $r \
        --base-url "http://127.0.0.1:${PORT[$n]}/v1" --tokenizer $model $extra --actor-id "$actor" --checkpoint "$ckpt" \
        --conc $((conc / 2)) --solve-slots $SLOTS >> $L/logs/client_${r}_${TAG}_${n}_$J.log 2>&1 &
      CL[$s]="${CL[$s]} $!"; GRP+=($!)
      sleep 20
    done
  done
  log "slot $s: $r clients up (${SRV[$s]}, $SLOTS solve slots each)"
}

stop_slot() {   # end the slot's clients and servers
  local c n
  for c in ${CL[$1]:-}; do kill -TERM -- -$c 2>/dev/null; done
  for n in ${SRV[$1]:-}; do kill -TERM -- -${SP[$n]} 2>/dev/null; done
  sleep 10
  for c in ${CL[$1]:-}; do kill -KILL -- -$c 2>/dev/null; done
  for n in ${SRV[$1]:-}; do kill -KILL -- -${SP[$n]} 2>/dev/null; done
  CL[$1]=""; SRV[$1]=""; ROLE[$1]=""
}

reap_slot() {   # K = number of the slot's clients still running; ended clients are reaped, crashes counted
  local c rc keep=""
  K=0
  for c in ${CL[$1]:-}; do
    if kill -0 $c 2>/dev/null; then K=$((K + 1)); keep="$keep $c"
    else wait $c 2>/dev/null; rc=$?; [ $rc -ne 0 ] && { CRASH=$((CRASH + 1)); log "slot $1: client $c ended rc=$rc"; }
    fi
  done
  CL[$1]=$keep
}

servers_alive() { local n; for n in ${SRV[$1]:-}; do kill -0 ${SP[$n]} 2>/dev/null || return 1; done; return 0; }

launch() {   # launch SLOT ROLE: server(s) + clients, restart budget per slot
  start_slot $1 $2 && ready_slot $1 && clients_slot $1 && return 0
  stop_slot $1; return 1
}

pick() {   # pick SLOT: PICK = the role this slot takes next ("" = none). A role whose clients ended anywhere in this run
  # had nothing claimable left (all done or held by live claims of other jobs) and is not started again.
  local r n held t
  PICK=""
  read LG LC < <(left)
  for r in g27 cs3; do
    [ "${ENDED[$r]:-0}" = 1 ] && continue
    [ $r = g27 ] && n=$LG || n=$LC
    held=0
    for t in A B; do
      [ $t != $1 ] && [ "${ROLE[$t]:-}" = $r ] && { [ $r = g27 ] && held=$((held + CAP_g27)) || held=$((held + CAP_cs3)); }
    done
    [ $n -gt $held ] && { PICK=$r; return; }
  done
}

read LG LC < <(left)
log "start on $HOST: units without a done marker g27 $LG, cs3 $LC; GPUs ${G[*]}; $NCPU CPUs, $SLOTS solve slots per client"
[ "$LG" -eq 0 ] && [ "$LC" -eq 0 ] && { log "nothing left: end"; [ -n "${R3B_LEFT_FILE:-}" ] && echo "0 0 0" > $R3B_LEFT_FILE; exit 0; }
ROLE[A]=""; ROLE[B]=""
if [ $LG -gt 0 ] && [ $LC -gt 0 ]; then RA=g27; RB=cs3
elif [ $LG -gt 0 ]; then RA=g27; RB=$( [ $LG -gt $CAP_g27 ] && echo g27 || echo "" )
else RB=cs3; RA=$( [ $LC -gt $CAP_cs3 ] && echo cs3 || echo "" )
fi
for s in A B; do
  [ $s = A ] && r=$RA || r=$RB
  [ -n "$r" ] || continue
  start_slot $s $r || { log "ABORT: slot $s GPUs not free"; exit 3; }
done
for s in A B; do
  [ -n "${ROLE[$s]:-}" ] || continue
  if ready_slot $s && clients_slot $s; then :; else stop_slot $s; NR[$s]=1; fi
done
T_LOG=0
while :; do
  act=0
  for s in A B; do
    [ -n "${ROLE[$s]:-}" ] || continue
    reap_slot $s
    if [ $K -gt 0 ] && ! servers_alive $s; then
      r=${ROLE[$s]}; log "slot $s: a $r server exited while its clients ran; restarting the slot"
      stop_slot $s; NR[$s]=$(( ${NR[$s]:-0} + 1 ))
      if [ ${NR[$s]} -le 2 ] && launch $s $r; then act=1; else log "slot $s: restart budget used; slot idle"; fi
      continue
    fi
    if [ $K -eq 0 ]; then
      r=${ROLE[$s]}; ENDED[$r]=1
      log "slot $s: $r clients ended"
      stop_slot $s
      pick $s
      if [ -n "$PICK" ]; then
        log "slot $s: switching to $PICK"
        launch $s $PICK || { NR[$s]=$(( ${NR[$s]:-0} + 1 )); log "slot $s: $PICK launch failed"; }
      fi
    fi
    [ -n "${ROLE[$s]:-}" ] && act=1
  done
  [ $act -eq 0 ] && break
  if [ $(( $(date +%s) - T_LOG )) -ge 1800 ]; then
    T_LOG=$(date +%s); read LG LC < <(left); log "progress: left g27 $LG, cs3 $LC; slots A=${ROLE[A]:-idle} B=${ROLE[B]:-idle}"
  fi
  sleep 30
done
read LG LC < <(left)
log "all clients ended: left g27 $LG, cs3 $LC (units still held by other live jobs count as left); crashed clients $CRASH"
[ -n "${R3B_LEFT_FILE:-}" ] && echo "$LG $LC $CRASH" > $R3B_LEFT_FILE
[ $CRASH -gt 0 ] && [ $(( LG + LC )) -gt 0 ] && exit 1
exit 0

#!/bin/bash
# drc train-pool controller v3 (12-06 ~13:10) = drc_ctl2.sh (j3092) with a lower concurrency and longest-remaining-first
# order. At 12:57 drc ran 48 requests with 4 waiting, KV 98% full, ~11 min per decision and 5.9 decisions/min: 41 T3
# episodes (prompts mean 38k, max 70k tokens) hold 854 of the ~907 decisions left, so the prefixes of episodes between
# decisions are evicted and re-computed. With $CONC (30) episodes in flight their prompts fit the KV cache, and the episodes
# with the most decisions left (the serial critical path) go first. Same problems (problems_drc3.jsonl, nothing moves):
#   1. j3092's bash ($RB3) is paused (j3091 $RB2, j3090 $RB and j3089 $BP stay paused), its client ($CP) stopped at its last
#      checkpointed decisions (partials snapshotted before/after, longest readable copy kept).
#   2. problems_drc4.jsonl = the 131 lines of problems_drc3.jsonl reordered: open episodes by decisions done (fewest
#      first), then problems with no file, then finished ones (skipped by the client).
#   3. The client (same command, --concurrency $CONC) runs against the same vLLM server; every 60 s this script looks for
#      gdrive:dopt_backup/$REL/HANDOVER and writes gdrive:dopt_backup/$REL/STATUS_drc every 10 min.
#   4a. HANDOVER present: client stopped at its last checkpointed decisions; GPU 4 released (vLLM stopped, j3092's,
#      j3091's, j3090's and j3089's paused bash killed, so gpu4.lock frees and Qwen4 proceeds); finished + partial episodes copied to
#      gdrive:dopt_backup/$HO/episodes/<method>; $HO/DRC_READY written; after trace writes $HO/TRACE_READY (its A40 slice
#      and shard-0 episodes), $HO/HANDOVER_READY is written: the set stage 45 fetches (SWITCH.env HANDOVER_SRC).
#   4b. Client done: GPU 4 released as above; the run dir relayed to gdrive:dopt_backup/$REL (no partials) and DONE
#      written, as trainpool_9b_drc.sh would (trace's final job waits for that DONE and for the A40 slice job).
set -uo pipefail
BP=${BP:?}; RB=${RB:?}; RB2=${RB2:?}; RB3=${RB3:?}; CP=${CP:?}; VP=${VP:?}; PORT=${PORT:?}
CONC=${CONC:-30}
W=/home/wxu/dopt_9b; T=/storage/wxu/dopt9b_tp; SOLV=/storage/wxu/dopt/solvers; H=$W/repo_meas
MERGED=$T/merged_run3; OUTD=$T/run; METHOD=cs3_qwen35_9b_merged
P=$OUTD/problems_drc3.jsonl; P2=$OUTD/problems_drc4.jsonl; SL=$OUTD/slice2_a40.jsonl
EPD=$OUTD/episodes/$METHOD; SNAP=$T/partial_snap4
REL=drc/storage/dopt9b_tp/run; HO=drc/storage/dopt9b_tp/handover
RCO="--contimeout 30s --timeout 300s --retries 5"
log() { echo "=== $(date '+%F %T') [drc tp ctl3] $*" | tee -a $OUTD/LOG.txt; }
abort() { log "ABORT: $*"; exit 2; }

export TMPDIR=$T/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8
TREE=$(cd $H/dopt && find . -name '*.py' -o -name 'FORMAT_V2' | LC_ALL=C sort | xargs sha1sum | sha1sum | cut -c1-8)
[ "$TREE" = eef0d7c3 ] || abort "harness tree $TREE"
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
ASHA=$(python3 -c "import json; print(json.load(open('$MERGED/MERGE.json'))['adapter_sha1'][:12])")
[ "$ASHA" = 072eadbc1d5d ] || abort "adapter sha1 $ASHA"
tr '\0' ' ' < /proc/$BP/cmdline | grep -q 'j3089/a1/user_body.sh' || abort "pid $BP is not j3089"
[ "$(ps -o stat= -p $BP | cut -c1)" = T ] || abort "j3089 ($BP) is not paused"
tr '\0' ' ' < /proc/$RB/cmdline | grep -q 'j3090/a1/user_body.sh' || abort "pid $RB is not j3090"
[ "$(ps -o stat= -p $RB | cut -c1)" = T ] || abort "j3090 ($RB) is not paused"
tr '\0' ' ' < /proc/$RB2/cmdline | grep -q 'j3091/a1/user_body.sh' || abort "pid $RB2 is not j3091"
[ "$(ps -o stat= -p $RB2 | cut -c1)" = T ] || abort "j3091 ($RB2) is not paused"
tr '\0' ' ' < /proc/$RB3/cmdline | grep -q 'j3092/a1/user_body.sh' || abort "pid $RB3 is not j3092"
[ "$(ps -o ppid= -p $CP | tr -d ' ')" = "$RB3" ] || abort "pid $CP is not j3092's child"
tr '\0' ' ' < /proc/$CP/cmdline | grep -q 'dopt.cli llm' || abort "pid $CP is not the client"
tr '\0' ' ' < /proc/$VP/cmdline | grep -q "api_server.*--port $PORT" || abort "pid $VP is not the vLLM server on $PORT"
ls -l /proc/$VP/fd | grep -q gpu4.lock || abort "the vLLM server holds no fd on gpu4.lock"
curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null || abort "vLLM not answering on $PORT"

nfin() { $HPY -c "
import json, os, sys
d, n = sys.argv[1], 0
for l in open(sys.argv[2]):
    p = os.path.join(d, json.loads(l)['problem_id'] + '__s0.jsonl')
    try:
        with open(p, 'rb') as f:
            f.seek(max(0, os.path.getsize(p) - 65536)); last = f.read().decode(errors='replace').strip().splitlines()[-1]
        r = json.loads(last); n += r.get('type') == 'footer' and not r.get('failed')
    except Exception:
        pass
print(n)" $EPD $1; }
ndec() { $HPY -c "
import json, sys
n = 0
try:
    for l in open(sys.argv[1]):
        n += json.loads(l).get('type') == 'decision'
except Exception:
    n = -1
print(n)" $1; }
ndec_all() { cat $EPD/*.jsonl $EPD/*.partial 2>/dev/null | grep -c '"type": "decision"'; }
gone() { local s; s=$(ps -o stat= -p $1 2>/dev/null | cut -c1); [ -z "$s" ] || [ "$s" = Z ]; }
stop_client() {   # $1 pid, $2 tag: stop at the last checkpointed decisions, keep the longest readable copy of each partial
  local c=$1 tag=$2 f b cur best src s n fix=0
  rm -rf $SNAP/$tag; mkdir -p $SNAP/$tag/a $SNAP/$tag/b
  cp -p $EPD/*.partial $SNAP/$tag/a/ 2>/dev/null
  kill -TERM $c 2>/dev/null
  for i in $(seq 60); do gone $c && break; sleep 1; done
  gone $c || { kill -KILL $c 2>/dev/null; sleep 3; }
  cp -p $EPD/*.partial $SNAP/$tag/b/ 2>/dev/null
  for f in $EPD/*.partial; do
    [ -e "$f" ] || continue
    b=$(basename $f); cur=$(ndec $f); best=$cur; src=""
    for s in b a; do [ -f $SNAP/$tag/$s/$b ] || continue; n=$(ndec $SNAP/$tag/$s/$b); [ "$n" -gt "$best" ] && { best=$n; src=$s; }; done
    [ -n "$src" ] && { cp -p $SNAP/$tag/$src/$b $f; fix=$((fix + 1)); log "restored $b from snapshot $tag/$src ($cur -> $best decisions)"; }
    [ "$best" -ge 0 ] || log "WARN: $b unreadable in every copy"
  done
  log "client $c stopped ($tag): $(ls $EPD/*.partial 2>/dev/null | wc -l) partials ($fix restored), $(ndec_all) decisions in all episode files"
}
release_gpu() {   # stop vLLM and the two paused shells: nothing then holds gpu4.lock, Qwen4's flock proceeds
  kill -TERM -- -$VP 2>/dev/null; sleep 15; kill -KILL -- -$VP 2>/dev/null
  kill -KILL $RB3 $RB2 $RB $BP 2>/dev/null; sleep 5
  local h; h=$(ls -l /proc/[0-9]*/fd 2>/dev/null | grep -c 'gpu4.lock')
  log "GPU 4 released: vLLM ($VP) stopped, j3092 ($RB3), j3091 ($RB2), j3090 ($RB) and j3089 ($BP) shells ended; fds on gpu4.lock now: $h ($(pgrep -af 'flock 9' | head -2 | tr '\n' ';'))"
}
status() {   # one line for the coordinator (gdrive:dopt_backup/$REL/STATUS_drc): progress, last-30-min rate, work left
  local line
  line=$($HPY -c "
import json, os, sys, time
d, P, st = sys.argv[1], sys.argv[2], sys.argv[3]
ids = [json.loads(l)['problem_id'] for l in open(P) if l.strip()]
fin = op = dec = least = 0
left = []
for i in ids:
    for suf, kind in (('__s0.jsonl', 'f'), ('__s0.jsonl.partial', 'p')):
        p = os.path.join(d, i + suf)
        if os.path.exists(p):
            n = sum(1 for l in open(p, errors='replace') if '\"type\": \"decision\"' in l)
            dec += n
            if kind == 'f':
                fin += 1
            else:
                op += 1; left.append(max(0, 40 - n))
            break
    else:
        left.append(40)
now = time.time()
open(st, 'a').write('%d %d\n' % (now, dec))
pts = [tuple(map(float, l.split())) for l in open(st) if l.strip()]
old = [p for p in pts if p[0] >= now - 1800]
rate = (dec - old[0][1]) / ((now - old[0][0]) / 60) if old and now - old[0][0] > 300 else float('nan')
rem = sum(left)
print('drc: %d of %d finished, %d open, %d not started; ~%d decisions left, the least advanced episode needs ~%d more; last 30 min %.1f decisions/min -> ~%.0f min of work at that rate'
      % (fin, len(ids), op, len(ids) - fin - op, rem, max(left or [0]), rate, rem / rate if rate == rate and rate > 0 else float('nan')))
" $EPD $P2 $OUTD/state_rate.txt)
  echo "$(date '+%F %T') $line" | tee $OUTD/STATUS_drc | rclone rcat gdrive:dopt_backup/$REL/STATUS_drc --contimeout 30s --timeout 120s 2>/dev/null
}

log "controller v3 start: j3089 $BP, j3090 $RB and j3091 $RB2 (paused), j3092 $RB3 / client $CP, vLLM $VP port $PORT; concurrency $CONC, longest-remaining first"
kill -STOP $RB3 || abort "SIGSTOP j3092 failed"; sleep 2
[ "$(ps -o stat= -p $RB3 | cut -c1)" = T ] || abort "j3092 not paused"
stop_client $CP takeover3

# ---- the same problems, reordered: open episodes with the fewest decisions first, then not started, then finished
$HPY -c "
import json, os, sys
P, d = sys.argv[1], sys.argv[2]
lines = [l for l in open(P) if l.strip()]
key = []
for l in lines:
    i = json.loads(l)['problem_id']
    f, p = os.path.join(d, i + '__s0.jsonl'), os.path.join(d, i + '__s0.jsonl.partial')
    if os.path.exists(f):
        key.append((2, 0))
    elif os.path.exists(p):
        key.append((0, sum(1 for r in open(p, errors='replace') if '\"type\": \"decision\"' in r)))
    else:
        key.append((1, 0))
order = sorted(range(len(lines)), key=lambda j: (key[j], j))
open(sys.argv[3], 'w').writelines(lines[j] for j in order)
print(len(lines), sum(k[0] == 0 for k in key), sum(k[0] == 1 for k in key), sum(k[0] == 2 for k in key))" $P $EPD $P2 > $OUTD/order4.log 2>&1 \
  || abort "reorder: $(cat $OUTD/order4.log)"
N2=$(wc -l < $P2)
[ "$N2" = "$(wc -l < $P)" ] || abort "problems_drc4.jsonl has $N2 lines, problems_drc3.jsonl $(wc -l < $P)"
log "problems_drc4.jsonl: $(cat $OUTD/order4.log) (lines, open, not started, finished); open episodes fewest-decisions first"

# ---- the client on drc's problems; HANDOVER poll every 60 s, STATUS every 10 min
HANDED=0; CRC=1
for TRY in 1 2 3; do
  $HPY -m dopt.cli llm --problems $P2 --base-url http://127.0.0.1:$PORT/v1 --model base \
    --tokenizer $MERGED --method $METHOD --actor-id "Qwen/Qwen3.5-9B@c2022362+run3@$ASHA(merged)" \
    --checkpoint "$MERGED (trace merge of run3/final sha1 $ASHA, merge_sft_adapter.py; fetched to drc)" --seeds 1 \
    --concurrency $CONC --think-budget 8000 --answer-cap 1024 --max-model-len 131072 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --no-token-ids --out $OUTD/episodes \
    >> $OUTD/logs/client.log 2>&1 &
  C=$!
  log "client try $TRY: pid $C, $N2 problems, $(nfin $P2) finished"
  k=0
  while ! gone $C; do
    if rclone lsf gdrive:dopt_backup/$REL/HANDOVER --contimeout 30s --timeout 120s >/dev/null 2>&1; then HANDED=1; break; fi
    [ $((k % 10)) = 0 ] && status
    k=$((k + 1)); sleep 60
  done
  [ $HANDED = 1 ] && break
  wait $C; CRC=$?
  n=$(nfin $P2)
  log "client try $TRY exit $CRC: $n of $N2 finished ($(grep -E 'Avg generation throughput' $OUTD/logs/vllm.log | tail -1 | sed 's/.*Avg generation throughput: //' | cut -c1-60))"
  [ $n -ge $N2 ] && break
done

if [ $HANDED = 1 ]; then
  log "HANDOVER on Drive ($(rclone cat gdrive:dopt_backup/$REL/HANDOVER 2>/dev/null | head -c 200)): handing drc's episodes to the H100s"
  stop_client $C handover; wait $C 2>/dev/null
  release_gpu
  rclone copy $EPD gdrive:dopt_backup/$HO/episodes/$METHOD --include '*.jsonl' --include '*.partial' $RCO >> $OUTD/logs/relay.log 2>&1 \
    || abort "hand-over copy to gdrive:dopt_backup/$HO failed (logs/relay.log)"
  rclone copy $OUTD gdrive:dopt_backup/$REL --exclude '*.partial' --exclude 'logs/vllm*' --exclude 'episodes/**' $RCO >> $OUTD/logs/relay.log 2>&1
  F0=$(nfin $P2); PA=$(ls $EPD/*.partial 2>/dev/null | wc -l)
  echo "$(date '+%F %T') drc: $F0 of $N2 finished, $PA partial; $(ndec_all) decisions" | rclone rcat gdrive:dopt_backup/$HO/DRC_READY $RCO \
    && log "drc episodes on gdrive:dopt_backup/$HO/episodes/$METHOD ($F0 finished, $PA partial); DRC_READY written"
  for i in $(seq 120); do
    rclone lsf gdrive:dopt_backup/$HO/TRACE_READY --contimeout 30s --timeout 120s >/dev/null 2>&1 && break; sleep 30
  done
  if rclone lsf gdrive:dopt_backup/$HO/TRACE_READY --contimeout 30s --timeout 120s >/dev/null 2>&1; then
    { rclone cat gdrive:dopt_backup/$HO/DRC_READY; rclone cat gdrive:dopt_backup/$HO/TRACE_READY; } 2>/dev/null \
      | rclone rcat gdrive:dopt_backup/$HO/HANDOVER_READY $RCO && log "HANDOVER_READY written (drc + trace episodes complete on gdrive:dopt_backup/$HO/episodes)"
  else
    log "TRACE_READY not on Drive after 60 min: HANDOVER_READY not written"; exit 6
  fi
  exit 0
fi

release_gpu
n=$(nfin $P2)
rclone copy $OUTD gdrive:dopt_backup/$REL --exclude '*.partial' --exclude 'logs/vllm*' $RCO >> $OUTD/logs/relay.log 2>&1 \
  && echo "$n of $N2 finished (shards $(cat $OUTD/SHARDS) minus the $(wc -l < $OUTD/slice_a40.jsonl) + $(wc -l < $SL) T2 problems of slice_a40.jsonl + slice2_a40.jsonl, run on the trace A40) $(date '+%F %T')" \
     | rclone rcat gdrive:dopt_backup/$REL/DONE --contimeout 20s --timeout 120s \
  && log "episodes relayed to gdrive:dopt_backup/$REL ($n of $N2 finished; DONE written)" \
  || { log "ABORT: relay to Drive failed (logs/relay.log)"; exit 9; }
[ $n -ge $N2 ] || exit 8

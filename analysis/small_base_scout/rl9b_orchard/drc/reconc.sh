#!/bin/bash
# 12-06 ~11:00. Lower the drc train-pool client's concurrency (88 -> $CONC) without releasing GPU 4 or gpu4.lock.
# Why: vLLM's KV cache (2,104,348 tokens) has been full since 09:15 (open episodes' prompts average 23.8k tokens, up
# to 60k; 88 at once need ~2.3M): prefix-cache hits fell 61% -> 2% and generation 1,000-1,200 -> ~430 tok/s.
# How: trainpool_9b_drc.sh (j3089, bash pid $BP, unchanged) is paused with SIGSTOP; its client ($CP) is stopped
# (per-decision checkpoints, a restarted client resumes; partials snapshotted before and after the stop); this
# script runs the same client command with --concurrency $CONC against the same vLLM server; then SIGCONT:
# j3089's own loop sees all episodes finished, stops vLLM, releases gpu4.lock (Qwen4 next), relays, writes DONE.
# j3089 (and the vLLM server) keep fd 9 on gpu4.lock the whole time, so the lock never frees in between.
set -uo pipefail
BP=${BP:?}; CP=${CP:?}; PORT=${PORT:?}; CONC=${CONC:-56}
W=/home/wxu/dopt_9b; T=/storage/wxu/dopt9b_tp; SOLV=/storage/wxu/dopt/solvers; H=$W/repo_meas
MERGED=$T/merged_run3; OUTD=$T/run; METHOD=cs3_qwen35_9b_merged; P=$OUTD/problems_drc.jsonl
EPD=$OUTD/episodes/$METHOD; SNAP=$T/partial_snap
log() { echo "=== $(date '+%F %T') [drc tp reconc] $*" | tee -a $OUTD/LOG.txt; }
STOPPED=0
cont() { [ $STOPPED = 1 ] && kill -CONT $BP 2>/dev/null && log "SIGCONT to j3089 ($BP): its loop takes over"; STOPPED=0; }
trap cont EXIT
trap 'log "signal: resuming j3089"; exit 9' TERM INT HUP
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
[ "$(ps -o ppid= -p $CP | tr -d ' ')" = "$BP" ] || abort "pid $CP is not j3089's child"
tr '\0' ' ' < /proc/$CP/cmdline | grep -q 'dopt.cli llm' || abort "pid $CP is not the client"
ls -l /proc/$BP/fd | grep -q gpu4.lock || abort "j3089 holds no fd on gpu4.lock"
curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null || abort "vLLM not answering on $PORT"
N=$(wc -l < $P)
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
print(n)" $EPD $P; }
# decisions in each partial (-1 = unreadable)
ndec() { $HPY -c "
import json, sys
for p in sys.argv[1:]:
    n = 0
    try:
        for l in open(p):
            n += json.loads(l).get('type') == 'decision'
    except Exception:
        n = -1
    print(p.rsplit('/', 1)[1], n)" "$@"; }

log "start: j3089 bash $BP, client $CP (concurrency 88), vLLM port $PORT; $(nfin) of $N finished; new concurrency $CONC"
kill -STOP $BP || abort "SIGSTOP failed"; STOPPED=1; sleep 2
[ "$(ps -o stat= -p $BP | cut -c1)" = T ] || abort "j3089 not stopped ($(ps -o stat= -p $BP))"
rm -rf $SNAP; mkdir -p $SNAP/a $SNAP/b
cp -p $EPD/*.partial $SNAP/a/
log "client children: $(ps -o pid=,args= --ppid $CP | cut -c1-80 | tr '\n' ';')"
kill -TERM $CP
for i in $(seq 60); do s=$(ps -o stat= -p $CP | cut -c1); { [ -z "$s" ] || [ "$s" = Z ]; } && break; sleep 1; done
s=$(ps -o stat= -p $CP | cut -c1); { [ -z "$s" ] || [ "$s" = Z ]; } || { kill -KILL $CP; sleep 3; }
cp -p $EPD/*.partial $SNAP/b/
# keep the longest readable copy of each partial (current, after-stop snapshot, before-stop snapshot)
fix=0
for f in $EPD/*.partial; do
  b=$(basename $f); cur=$(ndec $f | cut -d' ' -f2); best=$cur; src=""
  for s in b a; do [ -f $SNAP/$s/$b ] || continue; n=$(ndec $SNAP/$s/$b | cut -d' ' -f2); [ "$n" -gt "$best" ] && { best=$n; src=$s; }; done
  [ -n "$src" ] && { cp -p $SNAP/$src/$b $f; fix=$((fix + 1)); log "restored $b from snapshot $src ($cur -> $best decisions)"; }
  [ "$best" -ge 0 ] || log "WARN: $b unreadable in every copy"
done
log "client stopped; $(ls $EPD/*.partial | wc -l) partials ($fix restored), $(cat $EPD/*.partial | grep -c '"type": "decision"') decisions in them; $(nfin) of $N finished"
for TRY in 1 2 3; do
  $HPY -m dopt.cli llm --problems $P --base-url http://127.0.0.1:$PORT/v1 --model base \
    --tokenizer $MERGED --method $METHOD --actor-id "Qwen/Qwen3.5-9B@c2022362+run3@$ASHA(merged)" \
    --checkpoint "$MERGED (trace merge of run3/final sha1 $ASHA, merge_sft_adapter.py; fetched to drc)" --seeds 1 \
    --concurrency $CONC --think-budget 8000 --answer-cap 1024 --max-model-len 131072 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --no-token-ids --out $OUTD/episodes \
    >> $OUTD/logs/client.log 2>&1
  CRC=$?
  n=$(nfin)
  log "client (concurrency $CONC) try $TRY exit $CRC: $n of $N finished ($(grep -E 'Avg generation throughput' $OUTD/logs/vllm.log | tail -1 | sed 's/.*Avg generation throughput: //' | cut -c1-60))"
  [ $n -ge $N ] && break
done
cont

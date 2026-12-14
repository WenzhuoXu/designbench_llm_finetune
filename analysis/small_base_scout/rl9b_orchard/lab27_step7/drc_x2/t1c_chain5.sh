#!/bin/bash
# T1pub collection on drc GPU 4 for the round after step 7 (coordinator 12-14 10:3x: "keep it on T1pub 27B collection ...
# extend the extra-state list beyond order 7236 from the same source and by the same selection rule as the 237 (step-4 units
# first where they are missing, then the 27B units), in a new list file and a new chain copy"). The source (pool2 = the
# step-4 model's seed-1/2 episodes on the 9 T1pub train circuits, j3543; seed 0 not drawn from, as rounds 4-5) has no
# eligible prefix left outside the 375 + 237 (706 prefixes: 384 entries in the 375, 241 in the 237, 72 with < 6 calls left,
# 9 initial). New source episodes of the same model on the same circuits: seeds 3-4
# (code_s4train/eval_s4_t1pub_train_s34.sh, pid $1). Then, on the CPU:
#   1. pool_src_s34: hard links of the 18 seed-3/4 episodes; pool3 = t1c_pool2.py on them with pool2's settings.
#   2. render check of every pool3 entry (t1c_render_filter2.py) -> excl_render2_pool3.jsonl.
#   3. list: t1c_draw_rest.py (the 237's rule: pool entries with source "base", family T1pub, >= 6 calls left, render
#      exclusions removed, first entry per (episode, calls), every remaining entry taken, round-robin order with
#      random.Random(0)) with LOG_RE __s[34], orders from 7237, rounds from 127 -> states_x2.jsonl; MD5SUMS_t1c5.
#   4. collection in blocks of 20 states in order: per block the step-4 units, then the 27B units (t1c_drc5.sh = t1c_drc.sh
#      on states_x2.jsonl / pool3; same run dir coll/run; vLLM on 127.0.0.1 under the GPU-4 lock).
# STOP: coll/run/STOP. Not part of step 7 (Orchard's stage 94 reads only the 237).
set -uo pipefail
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
P=$1; MS=$T/meas_s4train_s34; X2=$C/states_x2.jsonl
log() { echo "=== $(date '+%F %T') [t1c chain5] $*" | tee -a $C/LOG.txt; }
done_n() { ls $C/run/C 2>/dev/null | grep -cE "^T1pub_(723[7-9]|72[4-9][0-9]|7[3-9][0-9][0-9]|[89][0-9]{3})__$1_[0-9]\.jsonl$"; }
log "waiting for the seed-3/4 episode run (pid $P)"
while kill -0 $P 2>/dev/null; do sleep 60; done
[ -e $MS/EVAL_DONE ] || { log "ABORT: $MS/EVAL_DONE missing (episode run failed)"; exit 3; }
E=$MS/runs/sft/episodes_T1pub/lab27s4_qwen35_9b
[ $(ls $E/*__s[34].jsonl | wc -l) -eq 18 ] || { log "ABORT: $(ls $E/*__s[34].jsonl | wc -l) seed-3/4 episodes, 18 expected"; exit 3; }
if [ ! -s $C/pool3/pool.jsonl ]; then
  SRC=$C/pool_src_s34/lab27s4_qwen35_9b
  rm -rf $C/pool_src_s34 $C/pool3.tmp; mkdir -p $SRC $C/pool3.tmp
  ln $E/*__s[34].jsonl $SRC/
  log "pool3 build: 18 seed-3/4 episodes linked into $SRC; t1c_pool2.py, pool2's settings, 18 workers"
  $HPY $C/t1c_pool2.py --problems $C/data/train.jsonl --runs $C/pool_src_s34 --tokenizer $M9 --out $C/pool3.tmp \
    --k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3 --workers 18 > $C/logs/pool3_build.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && [ -s $C/pool3.tmp/pool.jsonl ] || { log "ABORT: pool3 build rc=$rc ($(tail -3 $C/logs/pool3_build.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
  mv $C/pool3.tmp $C/pool3
fi
log "pool3: $($HPY -c "import json; r = json.load(open('$C/pool3/pool_report.json')); print(r['n_prefixes'], 'prefixes;', r['episodes'], r['by_source'], r['by_stratum'])")"
if [ ! -s $X2 ]; then
  PYTHONPATH=$H:$C $HPY $C/t1c_render_filter2.py $C/pool3 $C/pool3/pool.jsonl $M27 $M9 $C/excl_render2_pool3.jsonl > $C/logs/render2_pool3.out 2> $C/logs/render2_pool3.log \
    || { log "ABORT: render check failed ($(tail -2 $C/logs/render2_pool3.log | tr '\n' ' ' | cut -c1-300))"; exit 6; }
  log "render check of pool3 entries: $(tail -1 $C/logs/render2_pool3.out | cut -c1-300)"
  $HPY $C/s6/drest/t1c_draw_rest.py $C/pool3 $C/states_t1pub_v3.jsonl $C/excl_render2_pool3.jsonl $X2 7237 127 '__s[34]\.jsonl$' \
    > $C/s7x/draw_x2.json 2> $C/logs/draw_x2.log || { log "ABORT: draw failed ($(tail -2 $C/logs/draw_x2.log | tr '\n' ' ' | cut -c1-300))"; exit 6; }
  log "list states_x2.jsonl: $(wc -l < $X2) states (orders $(head -1 $X2 | grep -o '"order": [0-9]*' | cut -d' ' -f2)-$(tail -1 $X2 | grep -o '"order": [0-9]*' | cut -d' ' -f2)); $(tr -d '\n ' < $C/s7x/draw_x2.json | grep -o '"per_phase":{[^}]*}')"
fi
(cd $C && md5sum lab27_collect.py states_x2.jsonl pool3/pool.jsonl t1c_drc5.sh t1c_env.sh > MD5SUMS_t1c5.new && mv MD5SUMS_t1c5.new MD5SUMS_t1c5)
n=$(wc -l < $X2); M=0
while [ $M -lt $n ]; do
  [ -e $C/run/STOP ] && { log "STOP"; exit 0; }
  M=$((M + 20)); [ $M -gt $n ] && M=$n
  for R in cs3 g27; do
    [ -e $C/run/STOP ] && { log "STOP"; exit 0; }
    MAXST=$M ROLE=$R GPUS=4 bash $C/t1c_drc5.sh
    log "$R run ended (states cap $M of $n): step-4 $(done_n cs3), g27 $(done_n g27) units of orders >= 7237 done in run/C"
  done
done
log "end: states_x2.jsonl done ($n states)"

#!/bin/bash
# T1pub batch beyond order 7236 on drc (coordinator 12-14 10:5x: "do NOT run its 27B units ... What stays with you: (1) the
# state list beyond 7236 (same source and selection rule as the 237) as a new file; (2) the own-model (step-4 adapter) units
# for those states on drc GPU 4, as in the existing chain"). t1c_chain5.sh (stopped while it waited) without the 27B role:
# after the seed-3/4 source episodes (code_s4train/eval_s4_t1pub_train_s34.sh, pid $1): pool3 (t1c_pool2.py, pool2's
# settings), render check, list states_x2.jsonl by the 237's rule (t1c_draw_rest.py, orders from 7237, rounds from 127),
# MD5SUMS_t1c5; the list, draw summary, render exclusions and pool3 copied to gdrive:dopt_backup/lab27/x2; then one step-4
# run over the whole list (t1c_drc5.sh ROLE=cs3: 3 units per state, run dir coll/run, pushed to gdrive:dopt_backup/lab27/
# drc_t1c by sync_drc_t1c.sh every 30 min). GPU 4 is released when that run ends. STOP: coll/run/STOP.
set -uo pipefail
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
P=$1; MS=$T/meas_s4train_s34; X2=$C/states_x2.jsonl
log() { echo "=== $(date '+%F %T') [t1c chain5b] $*" | tee -a $C/LOG.txt; }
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
/usr/bin/rclone copy $X2 gdrive:dopt_backup/lab27/x2 -q && /usr/bin/rclone copy $C/s7x/draw_x2.json gdrive:dopt_backup/lab27/x2 -q \
  && /usr/bin/rclone copy $C/excl_render2_pool3.jsonl gdrive:dopt_backup/lab27/x2 -q && /usr/bin/rclone copy $C/MD5SUMS_t1c5 gdrive:dopt_backup/lab27/x2 -q \
  && /usr/bin/rclone copy $C/pool3 gdrive:dopt_backup/lab27/x2/pool3 --transfers 8 -q \
  && log "states_x2.jsonl ($(wc -l < $X2) states, md5 $(md5sum < $X2 | cut -c1-8)), draw summary, render exclusions, MD5SUMS_t1c5 and pool3 on Drive (gdrive:dopt_backup/lab27/x2)" \
  || log "Drive copy of the list and pool3 failed (local files kept)"
[ -e $C/run/STOP ] && { log "STOP"; exit 0; }
ROLE=cs3 GPUS=4 bash $C/t1c_drc5.sh
n=$(wc -l < $X2)
log "step-4 run ended: $(done_n cs3) of $((3 * n)) step-4 units of orders >= 7237 done in run/C; no 27B units here (they run elsewhere); GPU 4 released"

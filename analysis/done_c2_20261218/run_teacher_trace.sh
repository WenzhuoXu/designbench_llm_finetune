#!/bin/bash
# Teacher reference line (DONE_GEMINI Procedure 2, line 7; owner yes 12-18): DeepSeek-V4.1-Flash through OpenRouter plays
# the line's 40-call episodes on the four current held-out files, seeds 0-2, on trace CPU (partition batch).
# Harness = the line's 55159df (done_c3/harness_rs1, per-file identical to Orchard dopt_b1_9b/harness_rs1); episode code
# unchanged: `dopt.cli teacher` (TeacherActor: model deepseek/deepseek-v4.1-flash-1017, provider deepinfra/fp8 with no
# fallbacks, require_parameters, temperature 1.0, top_p 1.0, max_tokens 32768; acceptance by accept.py, one free redraw,
# up to 4 while thinking is only over budget). Reasoning effort per family as in the collections (T1/T2 high, T3/T4 low;
# T1pub/T2pub take their family's level). Think budget 8,000 student tokens (Qwen3.5-9B tokenizer), answer cap 1,024,
# k_recent 3, max_model_len 131072 (the line's prompt fit). Never rows (held-out problems).
# Money: whole families in the order T4, T2pub, T1pub, T3 (stored v4 teacher cost per full episode .040 / .052 / .118 /
# .160 USD). A family starts only if the key's remaining balance minus 1.2 x its projected cost stays >= 0.50 USD and
# the line's spend stays <= CAP (15 USD); while it runs, a watcher stops every client when the remaining balance falls
# under 0.50 USD (STOPPED file). Rerunning resumes: finished episodes are skipped.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt; W=$S/done_c3; T=$W/teacher
PY=$S/envs/harness/bin/python
H=$W/harness_rs1
TOK=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
KEY=/trace/home/wxu2/.openrouter_key
CAP=${CAP:-15.0}; FLOOR=0.50
export PYTHONPATH=$H DOPT_CODE=$H HF_HOME=$S/hf/home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XDG_CACHE_HOME=$S/cache/xdg
export AGF_TMP=/tmp/agf_${USER}_${SLURM_JOB_ID:-login}; mkdir -p $AGF_TMP $T/logs $T/episodes
log() { echo "$(date '+%F %T') $*" | tee -a $T/LOG.txt; }
[ "$(cat $H/COMMIT)" = 55159df ] || { log "ABORT: harness is not 55159df"; exit 3; }
[ -e $T/STOPPED ] && { log "ABORT: $T/STOPPED exists ($(cat $T/STOPPED)); remove it only after the limit is raised"; exit 4; }
declare -A PF=([T4]=$W/data/T4.jsonl [T2pub]=$W/data/T2pub.jsonl [T1pub]=$W/data/T1pub.jsonl [T3]=$W/data/T3.jsonl)
declare -A MD=([T4]=6b967bd3 [T2pub]=d74694f2 [T1pub]=0e77b22a [T3]=3616ee6f)
declare -A EF=([T4]=low [T2pub]=high [T1pub]=high [T3]=low)
declare -A RATE=([T4]=0.040 [T2pub]=0.052 [T1pub]=0.118 [T3]=0.160)
ORDER=${ORDER:-"T4 T2pub T1pub T3"}
remaining() { $PY $W/code/key_status.py $KEY | $PY -c "import json,sys; print(json.load(sys.stdin)['limit_remaining'])"; }
line_spent() { cat $T/logs/client_*.log 2>/dev/null | $PY -c "
import json,sys
s=0.0
for l in sys.stdin:
    if l.startswith('{\"episode\"'):
        s+=json.loads(l).get('cost_usd') or 0.0
print(round(s,4))"; }
for F in $ORDER; do
  [ "$(md5sum < ${PF[$F]} | cut -c1-8)" = ${MD[$F]} ] || { log "ABORT: ${PF[$F]} md5"; exit 5; }
  $PY -m dopt.solver_check ${PF[$F]} --per source --n 1 > $T/logs/$F.check.log 2>&1 \
    || { log "ABORT: $F solver check failed: $(tail -3 $T/logs/$F.check.log | tr '\n' ' ' | cut -c1-300)"; exit 6; }
  log "$F solver check: $(grep -ciE 'exact' $T/logs/$F.check.log) exact line(s); $(tail -1 $T/logs/$F.check.log | cut -c1-160)"
done
for F in $ORDER; do
  IDS=$($PY -c "import json,sys; print(' '.join(json.loads(l)['problem_id'] for l in open(sys.argv[1]) if l.strip()))" ${PF[$F]})
  todo=$(PYTHONPATH=$H $PY -c "
import sys; from dopt.cli import _finished
print(sum(1 for p in sys.argv[2:] for s in range(3) if not _finished('%s/%s__s%d.jsonl' % (sys.argv[1], p, s))))" \
    $T/episodes/teacher_dsv41f $IDS)
  [ $todo -eq 0 ] && { log "$F: all episodes present"; continue; }
  R=$(remaining); SP=$(line_spent)
  NEED=$($PY -c "print(round($todo*${RATE[$F]}*1.2,4))")
  $PY -c "import sys; sys.exit(0 if ($R - $NEED >= $FLOOR and $SP + $NEED <= $CAP) else 1)" \
    || { log "STOP before $F: $todo episodes projected $NEED USD, key remaining $R, line spent $SP (floor $FLOOR, cap $CAP)"; exit 0; }
  log "$F start: $todo episodes, effort ${EF[$F]}, projected $NEED USD; key remaining $R, line spent $SP"
  PIDS=""
  for p in $IDS; do
    $PY -m dopt.cli teacher --problems ${PF[$F]} --problem-ids $p --tokenizer $TOK --key-file $KEY \
      --provider deepinfra/fp8 --effort ${EF[$F]} --max-tokens 32768 --answer-cap 1024 --max-model-len 131072 \
      --think-budget 8000 --k-recent 3 --seeds 3 --method teacher_dsv41f --out $T/episodes \
      >> $T/logs/client_${F}_$p.log 2>&1 &
    PIDS="$PIDS $!"
  done
  while :; do
    alive=0; for x in $PIDS; do kill -0 $x 2>/dev/null && alive=1; done
    [ $alive -eq 0 ] && break
    R=$(remaining)
    if [ -n "$R" ] && $PY -c "import sys; sys.exit(0 if $R < $FLOOR else 1)"; then
      for x in $PIDS; do kill -TERM $x 2>/dev/null; done
      echo "key remaining $R < $FLOOR at $(date '+%F %T') during $F" > $T/STOPPED
      log "STOPPED during $F: key remaining $R"; wait; exit 0
    fi
    # rate check: mean API-reported cost per finished episode of this family against 1.5 x the stored rate
    cat $T/logs/client_${F}_*.log 2>/dev/null | $PY -c "
import json,sys
c=[json.loads(l).get('cost_usd') or 0.0 for l in sys.stdin if l.startswith('{\"episode\"')]
r=sum(c)/len(c) if c else 0.0
sys.exit(1 if c and r > 1.5*float(sys.argv[1]) else 0)" ${RATE[$F]} \
      || { [ -e $T/ALERT_RATE_$F ] || { echo "$(date '+%F %T') $F mean cost per episode above 1.5 x ${RATE[$F]}" > $T/ALERT_RATE_$F; log "ALERT: $F rate above 1.5 x stored"; }; }
    sleep 60
  done
  log "$F done: line spent $(line_spent) USD; key remaining $(remaining)"
done
log "ALL FAMILIES DONE"

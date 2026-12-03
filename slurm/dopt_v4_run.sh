#!/bin/bash
# v4 runs on trace (coordinator order 12-02 night). Resumable; safe to resubmit.
# As each family's READY lands in $V4/<FAM>/READY:
#   1. solver check: design0 of the first 2 train + 2 heldout records reproduce their stored reading
#      under this checkout, exactly; otherwise the family waits (log says CODE MISMATCH)
#   2. relay the family dir to Drive (gbk keep) and write a RELAYED marker there (the drc base arm waits for it)
#   3. gates on heldout: uniform, greedy, phi_select, evo; 3 seeds          -> $R/gates_<FAM>
#   4. teacher on train (prompt format v2; refuses without dopt/FORMAT_V2): deepinfra/fp8, effort per
#      family ($EFFORT), think 8000, B 40, k 3; one spend cap for the run ($CAP, ledger $R/cost_ledger.tsv)
#      -> $R/teacher_<FAM>
#   5. replay-verify both
# When the teacher runs of all four families are done (or at the deadline): rows (format v2: all
# eligible rows up to 750 per family, repair first; heldout problems and groups excluded; pilot1
# episodes are not used, their prompts predate v2). A family short of 750 is topped up with second
# episodes on its repair starts, then its headroom starts, within the cap; rows are rebuilt.
# Then Drive backup of $R.
#   bash slurm/dopt_v4_run.sh            (FAMS="T2 T3 T1 T4" HOURS=11 CAP=40 by default)
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
PY=$S/envs/harness/bin/python
TOK=$S/hf/Qwen3.8-27B-tok
V4=$S/data/families/v4
R=$S/runs/harness/v4
CAP=${CAP:-40}
EFFORT=${EFFORT:-"T1=high,T2=high,T3=low,T4=low"}
QUOTA=${QUOTA:-750}
FAMS=${FAMS:-"T2 T3 T1 T4"}
HOURS=${HOURS:-11}
GW=${GATE_WORKERS:-12}
RC=${RCLONE:-$HOME/bin/rclone}
DREL=trace/scratch/dopt/data/families/v4
export CONDA_PKGS_DIRS=$S/cache/conda_pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg HF_HOME=$S/hf/home
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 TMPDIR=$S/tmp
cd /trace/home/wxu2/dopt/repo/harness
mkdir -p $R/state $R/logs $TMPDIR
END=$(( $(date +%s) + HOURS * 3600 ))
log() { echo "=== $(date '+%F %T') $*"; }

family() {   # runs in the background, one per family
  local F=$1 D=$V4/$1 L=$R/logs/$1
  log "$F: READY seen"
  if [ ! -f $R/state/$F.checked ]; then
    if $PY -m dopt.solver_check $D/train.jsonl $D/heldout.jsonl --per source --n 1 --out $R/state/$F.check.json > $L.check.log 2>&1; then
      touch $R/state/$F.checked; log "$F: solver check exact"
    else
      log "$F: CODE MISMATCH (see $L.check.log); family waits"; rm -f $R/state/$F.started; return 1
    fi
  fi
  if [ ! -f $R/state/$F.relayed ]; then
    ~/bin/gbk.sh $D $DREL/$F keep > $L.relay.log 2>&1 && \
      $RC copyto $D/READY gdrive:dopt_backup/$DREL/$F/RELAYED >> $L.relay.log 2>&1 && touch $R/state/$F.relayed
    log "$F: relayed to Drive ($(cat $R/state/$F.relayed >/dev/null 2>&1 && echo ok || echo FAILED))"
  fi
  $PY -m dopt.cli run --problems $D/heldout.jsonl --methods uniform,greedy,phi_select,evo --seeds 3 \
      --workers $GW --out $R/gates_$F > $L.gates.log 2>&1 &
  local GP=$!
  if [ ! -f dopt/FORMAT_V2 ]; then
    log "$F: checkout lacks dopt/FORMAT_V2; no teacher episodes"; wait $GP; rm -f $R/state/$F.started; return 1
  fi
  # paid generation waits for the coordinator's GO (after the Gemini check of the format diff)
  while [ ! -f $R/state/GO_TEACHER ]; do
    [ -f $R/state/$F.gowait ] || { log "$F: gates running; teacher waits for GO ($R/state/GO_TEACHER)"; touch $R/state/$F.gowait; }
    if [ $(date +%s) -ge $END ]; then log "$F: no GO teacher before the deadline"; wait $GP; return 1; fi
    sleep 60
  done
  log "$F: GO teacher ($(head -c 200 $R/state/GO_TEACHER | tr '\n' ' '))"
  $PY -m dopt.pilot teacher --problems $D/train.jsonl --out $R/teacher_$F --effort "$EFFORT" --think-budget 8000 \
      --k-recent 3 --workers 40 --cap $CAP --ledger $R/cost_ledger.tsv --tokenizer $TOK > $L.teacher.log 2>&1
  log "$F: teacher exit $? ($(tail -1 $L.teacher.log | cut -c1-200))"
  wait $GP; log "$F: gates exit $?"
  $PY -m dopt.cli verify --episodes $R/gates_$F --problems $D/heldout.jsonl --workers $GW --out $R/verify_gates_$F.json > $L.verify.log 2>&1
  $PY -m dopt.cli verify --episodes $R/teacher_$F --problems $D/train.jsonl --workers 6 --out $R/verify_teacher_$F.json >> $L.verify.log 2>&1
  $PY -m dopt.cli score --episodes $R/gates_$F --out $R/score_gates_$F.json >> $L.verify.log 2>&1
  log "$F: verify gates $(cut -c1-120 $R/verify_gates_$F.json | head -c 120 | tr -d '\n') teacher $(head -c 120 $R/verify_teacher_$F.json | tr -d '\n')"
  touch $R/state/$F.done
}

log "start $(hostname) families: $FAMS cap \$$CAP effort $EFFORT max_model_len $($PY -c 'from dopt.context import MAX_MODEL_LEN; print(MAX_MODEL_LEN)')"
while :; do
  for F in $FAMS; do
    # a family starts when its READY has landed AND the families' code that wrote it is merged into
    # this checkout ($R/state/<FAM>.code_ok, written after the merge)
    if [ -f $V4/$F/READY ] && [ ! -f $R/state/$F.code_ok ] && [ ! -f $R/state/$F.waitlog ]; then
      log "$F: READY seen ($(head -c 200 $V4/$F/READY | tr '\n' ' ')); waiting for code_ok"; touch $R/state/$F.waitlog
    fi
    if [ -f $V4/$F/READY ] && [ -f $R/state/$F.code_ok ] && [ ! -f $R/state/$F.started ]; then
      touch $R/state/$F.started
      family $F &
    fi
  done
  ndone=0; for F in $FAMS; do [ -f $R/state/$F.done ] && ndone=$((ndone + 1)); done
  [ $ndone -eq $(echo $FAMS | wc -w) ] && break
  [ $(date +%s) -ge $END ] && { log "deadline; families done: $ndone"; break; }
  sleep 120
done
wait
log "teacher spend: \$$($PY -c "from dopt.pilot import ledger_total; print(round(ledger_total('$R/cost_ledger.tsv'), 4))")"

# rows: v4 teacher episodes only; heldout problems and groups excluded
build_rows() {
  EPS=""; PROBS=""; HELD=""
  for F in $FAMS; do
    [ -f $R/state/$F.done ] || continue
    EPS="$EPS,$R/teacher_$F"; PROBS="$PROBS,$V4/$F/train.jsonl"; HELD="$HELD,$V4/$F/heldout.jsonl"
  done
  EPS="${EPS#,}"; PROBS="${PROBS#,}"; HELD="${HELD#,}"
  [ -n "$EPS" ] || return 1
  mkdir -p $R/rows
  $PY -m dopt.cli rows --episodes "$EPS" --problems "$PROBS" ${HELD:+--exclude-problems-of "$HELD"} \
      --tokenizer $TOK --balance strata --quota $QUOTA --out $R/rows/rows_v4.jsonl > $R/logs/rows.log 2>&1
  log "rows exit $?: $(tail -c 800 $R/logs/rows.log)"
}
build_rows
# top-up: second episodes for short families, repair starts first, then headroom starts (within the cap)
for KIND in repair headroom; do
  SHORT=$($PY -c "
import json
r = json.load(open('$R/rows/rows_v4.jsonl.report.json'))['balance']
print(' '.join(f for f, v in r.items() if v.get('short_by', 0) > 0))" 2>/dev/null)
  [ -n "$SHORT" ] || break
  for F in $SHORT; do
    IDS=$($PY -c "
import json
print(','.join(p['problem_id'] for p in map(json.loads, open('$V4/$F/train.jsonl')) if p.get('start') == '$KIND'))")
    [ -n "$IDS" ] || continue
    log "$F: short of $QUOTA rows; second episodes on $KIND starts"
    $PY -m dopt.pilot teacher --problems $V4/$F/train.jsonl --problem-ids "$IDS" --seeds 2 --out $R/teacher_$F \
        --effort "$EFFORT" --think-budget 8000 --k-recent 3 --workers 40 --cap $CAP --ledger $R/cost_ledger.tsv \
        --tokenizer $TOK >> $R/logs/$F.teacher.log 2>&1
    $PY -m dopt.cli verify --episodes $R/teacher_$F --problems $V4/$F/train.jsonl --workers 6 \
        --out $R/verify_teacher_$F.json >> $R/logs/$F.verify.log 2>&1
  done
  build_rows
done
log "teacher spend (this run): \$$($PY -c "from dopt.pilot import ledger_total; print(round(ledger_total('$R/cost_ledger.tsv'), 4))")"
~/bin/gbk.sh $R trace/scratch/dopt/runs/harness/v4 keep
log "done"

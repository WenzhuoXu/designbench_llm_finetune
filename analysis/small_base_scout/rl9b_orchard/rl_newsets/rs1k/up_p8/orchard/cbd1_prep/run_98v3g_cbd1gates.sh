#!/bin/bash
# run_98v3g_cbd1gates.sh: body of chain stage 98v3g_cbd1gates (cbd1 build, 12-22): Gates 1-3 of the finished Stream 1
# roots (Orchard + drc's on Drive) and Stream 2 roots, many roots at once (cbd_gates_par.py: cbd_gates.do_root unchanged,
# one root per process), into cbd1_s4/g_s1 and g_s2, which stage 98v4's serial pass then finds complete. Roots gated
# beforehand in cbd1_build/gpar_s1 (same code) are copied, not recomputed. CPU only; the GPUs stay free.
# Chain USR1 -> exit 75 (resumable: per-root files kept). cbd1_s4/STOP -> exit 0. Failure -> cbd1_s4g/ABORTED, exit 0.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D4=$R9/cbd1_s4; XG=$R9/cbd1_s4g; CB=$D4/code; CG=$XG/code; B=$R9/cbd1_build
D1=$R9/cbd1_s1; D2=$R9/cbd1_s2; C1=$D1/code; I=$R9/impl_mfr1; H=$R9/harness_rs1
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98v3g_cbd1gates
mkdir -p $D4/logs
LOG=$D4/RUN_LOG.txt
log() { echo "$(date '+%F %T') [cbd1 gates] $*" | tee -a $LOG; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $XG/ABORTED; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
[ -e $D4/GATES_DONE ] && { log "GATES_DONE present: nothing to do"; exit 0; }
[ -e $D4/STOP ] && { log "cbd1_s4/STOP present: nothing to do"; exit 0; }
( cd $CG && md5sum -c --quiet MD5SUMS_s4g ) && ( cd $CB && md5sum -c --quiet MD5SUMS_s4 ) || abort "code md5 mismatch"
START=/tmp/${ME}_body_${SLURM_JOB_ID:-$$}; touch $START
usr1() { [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CBD_STOP_FILE=$D4/STOP
SOLV=$W/dopt/solvers; O=$D4/cpu
export W R9 D4 CB C1 CG I H SOLV O     # read by HENV inside the steps' own bash
HENV() {   # the oracle environment of stage 98v2 (run_cpu_orch.sh), caches of this stage
  mkdir -p $O/cache/fin_t4 $O/cache/fin_t3 $O/cache/op1p $O/tmp/agf
  export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
  export DOPT_PY=${DOPT_PY:-$SOLV/bin/python_pinned} DOPT_CODE=$H OMP_NUM_THREADS=1
  export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$O/tmp/agf
  export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
  export DOPT_T4D1_FIN_CACHE=$O/cache/fin_t4 DOPT_PKB1_T3_KIT=$R9/pkb1_prep/kit_t3 DOPT_PKB1_T3_FIN_CACHE=$O/cache/fin_t3
  export DOPT_T1P_CACHE=$O/cache/op1p DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json DOPT_LS_STABLE=$I/configs/s_table_imp1.json
  export PYTHONNOUSERSITE=1 PYTHONPATH=$R9/t4d1_prep/site:$R9/t4d1_prep/kit:$H:$I:$CB:$C1:$CG
}
CP=""
stop_all() { [ -n "$CP" ] && ub_stop_tree $ME $CP 60; CP=""; }
bg() {   # LOGFILE CMD...: USR1 -> 75, STOP -> 0
  local lf=$1; shift
  setsid "$@" >> $lf 2>&1 &
  CP=$!
  while kill -0 $CP 2>/dev/null; do
    if usr1; then log "chain USR1: stopping (resumable)"; ub_fix_marker $ME; stop_all; ub_fix_marker $ME; rm -f $START; exit 75; fi
    if [ -e $D4/STOP ]; then log "cbd1_s4/STOP: stopping (per-root files kept)"; stop_all; rm -f $START; exit 0; fi
    sleep 20
  done
  wait $CP; local rc=$?; CP=""; return $rc
}
PROCS=$(( ${SLURM_CPUS_ON_NODE:-$(nproc)} - 8 )); [ $PROCS -ge 4 ] || PROCS=4
# ---- drc roots from Drive (the same fetch as stage 98v4; 98v4 then finds them in place)
DRC=""
for tag in b a; do
  if rclone lsf gdrive:dopt_backup/drc/cbd1/s1_drc_$tag/COUNT.txt --contimeout 30s --timeout 120s >/dev/null 2>&1; then
    if [ ! -s $D4/drc_$tag/COUNT.txt ]; then
      rm -rf $D4/drc_$tag.tmp && rclone copy gdrive:dopt_backup/drc/cbd1/s1_drc_$tag $D4/drc_$tag.tmp -l --contimeout 30s --timeout 600s \
        >> $D4/logs/drc_fetch.log 2>&1 && [ -s $D4/drc_$tag.tmp/COUNT.txt ] && mv $D4/drc_$tag.tmp $D4/drc_$tag \
        || { log "drc roots $tag: fetch failed (logs/drc_fetch.log)"; continue; }
    fi
    DRC=$D4/drc_$tag/roots; log "drc roots: $(cat $D4/drc_$tag/COUNT.txt) ($tag)"; break
  fi
done
[ -n "$DRC" ] || log "drc roots: none on Drive; Stream 1 = Orchard's roots"
export CBD_PATH_MAP="/storage/wxu/cbd1/s1/roots=${DRC:-/nonexistent};/storage/wxu/cbd1/starts=$D1/starts"


log "gates: Stream 1 ($D1/s1/roots${DRC:+ + $DRC}), Stream 2 ($D2/s2/roots), $PROCS processes"
bg $D4/logs/gates_par_s1.log bash -c "$(declare -f HENV); HENV; cd $D4 && exec \$DOPT_PY $CG/cbd_gates_par.py --stream s1 --roots-dir $D1/s1/roots ${DRC} --out $D4/g_s1 --seed $B/gpar_s1 --procs $PROCS" \
  || abort "Stream 1 gates failed ($(tail -2 $D4/logs/gates_par_s1.log | tr '\n' ' ' | cut -c1-300))"
if [ -d $D2/s2/roots ]; then
  bg $D4/logs/gates_par_s2.log bash -c "$(declare -f HENV); HENV; cd $D4 && exec \$DOPT_PY $CG/cbd_gates_par.py --stream s2 --roots-dir $D2/s2/roots --out $D4/g_s2 --seed $B/gpar_s2 --procs $PROCS" \
    || abort "Stream 2 gates failed ($(tail -2 $D4/logs/gates_par_s2.log | tr '\n' ' ' | cut -c1-300))"
fi
log "gates: s1 $(wc -l < $D4/g_s1/roots.jsonl 2>/dev/null) roots / $(wc -l < $D4/g_s1/turns.jsonl 2>/dev/null) turns; s2 $(wc -l < $D4/g_s2/roots.jsonl 2>/dev/null) roots / $(wc -l < $D4/g_s2/turns.jsonl 2>/dev/null) turns"
rm -f $START
exit 0

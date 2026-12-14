#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh), CPU only, seconds: writes rs1's one start variable rs1_prep/START.env right after
# stage 86_evallab27s6_9b ends, so stage 87 starts with no GPU waiting (coordinator 12-13): start = the lab27 step-6
# adapter (lab27/step6/work/run/final, sha1 taken here) if and only if, in stage 86's T1pub paired table against cs3
# (lab27/step6/work/meas/pair3_lab27s6_vs_cs3_T1pub), the 'mean over seeds' row for all problems has a before-both-
# feasible difference that is positive and larger than both of its standard errors (problems; seeds); otherwise cs3.
# Stage 86 failed, or the table not there 15 minutes after stage 86 ended: cs3. The rule is rs1_prep/start_rule.py; the
# file is written by rs1_prep/write_start.sh (temp name + mv; refuses when START.env exists). The row read and the
# choice are kept in rs1_prep/START_DECISION.txt.
# Exit codes: 0 START.env written (or already there); 2 usr1_boundary.sh / rule files missing; 4 write_start.sh failed;
# 75 chain USR1 while waiting for the table.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; S6=$R9/lab27/step6; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=86_zrs1start_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -s $P/START.env ] && { log "$P/START.env exists: $(grep -v '^#' $P/START.env | tr '\n' ' ')"; exit 0; }
[ -s $P/start_rule.py ] && [ -s $P/write_start.sh ] || { log "ABORT: $P/start_rule.py or write_start.sh missing"; exit 2; }
TAB=$S6/work/meas/pair3_lab27s6_vs_cs3_T1pub; DEC=$P/START_DECISION.txt
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START; T0=$(date +%s)
CH=""; WHY=""; OUT=""
if [ -e $CHAIN_DIR/stages/86_evallab27s6_9b.failed ]; then
  CH=cs3; WHY="stage 86 failed ($(cat $CHAIN_DIR/stages/86_evallab27s6_9b.failed | tr '\n' ' '))"
else
  until [ -s $TAB.json ] && [ -s $TAB.md ]; do
    [ $(( $(date +%s) - T0 )) -lt 900 ] || break
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then log "chain USR1 while waiting for $TAB"; rm -f $START; exit 75; fi
    sleep 20
  done
  if [ -s $TAB.json ] && [ -s $TAB.md ]; then
    OUT=$(python3 -I $P/start_rule.py $TAB.json $TAB.md 2>&1); CH=$(echo "$OUT" | head -1)
    case $CH in step6|cs3) WHY="rule on $TAB";; *) WHY="start_rule.py gave no choice ($(echo "$OUT" | tail -1 | cut -c1-200))"; CH=cs3;; esac
  else
    CH=cs3; WHY="$TAB not there 15 minutes after stage 86 ended"
  fi
fi
rm -f $START
log "choice $CH: $WHY"; [ -n "$OUT" ] && echo "$OUT"
WS=$(bash $P/write_start.sh $CH 2>&1); rc=$?
echo "$WS"
{ echo "time: $(date '+%F %T') on $(hostname -s) job ${SLURM_JOB_ID:-none}"; echo "choice: $CH"; echo "why: $WHY"; echo "table: $TAB.md"
  [ -n "$OUT" ] && echo "$OUT"; echo "write_start.sh rc=$rc: $WS"; } > $DEC.tmp && mv $DEC.tmp $DEC
[ $rc -eq 0 ] || { log "ABORT: write_start.sh $CH failed"; exit 4; }
log "wrote $P/START.env ($CH); record $DEC"
exit 0

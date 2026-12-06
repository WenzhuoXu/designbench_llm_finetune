#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): the 9B train-pool episodes on the four H100s = scripts/trainpool_9b_orchard.sh with
# the settings in /project/community/wxu2/dopt_b1_9b/SWITCH.env (start weights, hand-over episodes, output dir).
# Installed by the coordinator from dopt_sft/pending at the switch (runbook step 2.3).
#   - Finished episodes are skipped, <episode>.jsonl.partial checkpoints resume, failed ones rerun (dopt/cli.py cmd_llm).
#   - Chain USR1 (time limit in 10 min) -> the client and the four vLLM servers are stopped -> rc 75; the successor job
#     resumes from the checkpoints.
#   - After all 200: verify + score + Drive relay to <TRAINPOOL_REL> (what build_pool_9b_trace.sh fetches), rc 0.
# Exit codes: 0 done, 2 SWITCH.env / inputs missing, 75 stopped at the chain's time limit (resumable), other = the
# script's own code (8 = episodes still unfinished after 3 client tries).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
CONF=$R9/SWITCH.env
log() { echo "$(date '+%F %T') [45_trainpool_9b] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (the coordinator writes it at the switch; template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}" "${TRAINPOOL_OUT:?SWITCH.env: TRAINPOOL_OUT unset}" "${TRAINPOOL_REL:?SWITCH.env: TRAINPOOL_REL unset}"
case "$(realpath -m $MODEL)/$(realpath -m $TRAINPOOL_OUT)/" in
  *$W/dopt_b1/*) log "ABORT: SWITCH.env points into the 27B's $W/dopt_b1"; exit 2 ;;
esac
export MODEL OUT=$TRAINPOOL_OUT REL=$TRAINPOOL_REL
export MODEL_SRC=${MODEL_SRC:-} MODEL_SUMS_SRC=${MODEL_SUMS_SRC:-} HANDOVER_SRC=${HANDOVER_SRC:-} ADAPTER_SRC=${ADAPTER_SRC:-}
[ -f $OUT/DONE ] && { log "$OUT/DONE exists: nothing to do"; exit 0; }
mkdir -p $OUT
# Hand-over from the single-H100 general-partition run (trainpool_9b_1gpu.sbatch) in the same $OUT: ask it to stop at
# its next poll ($OUT/STOP), wait until its RUNNING marker is gone (it removes it on exit), then resume its episodes.
# Two clients never write the same episode files: if it has not exited within 20 min this stage refuses (rc 2).
if [ -s $OUT/RUNNING ]; then
  log "a train-pool run holds $OUT ($(cat $OUT/RUNNING)): touching $OUT/STOP and waiting for it to exit"
  touch $OUT/STOP
  for i in $(seq 1 40); do [ -s $OUT/RUNNING ] || break; sleep 30; done
  if [ -s $OUT/RUNNING ]; then
    read J HST PID < $OUT/RUNNING
    if [ "$J" != "-" ] && squeue -h -j $J 2>/dev/null | grep -q .; then
      log "ABORT: run $(cat $OUT/RUNNING) still alive 20 min after STOP"; exit 2
    fi
    log "stale RUNNING marker ($(cat $OUT/RUNNING); its job is gone): removed"; rm -f $OUT/RUNNING
  fi
  log "the earlier run has stopped; resuming its episodes"
fi
touch $OUT/.stage_start
log "start on $(hostname) job ${SLURM_JOB_ID:-x}: MODEL=$MODEL OUT=$OUT REL=$REL MODEL_SRC=${MODEL_SRC:-none} HANDOVER_SRC=${HANDOVER_SRC:-none} ADAPTER_SRC=${ADAPTER_SRC:-none}"
setsid bash $R9/scripts/trainpool_9b_orchard.sh &
TP=$!
while kill -0 $TP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $OUT/.stage_start ]; then
    log "chain USR1: stopping the train-pool run (episodes are checkpointed per decision)"
    kill -TERM -- -$TP 2>/dev/null
    for i in $(seq 1 60); do kill -0 $TP 2>/dev/null || break; sleep 2; done
    kill -KILL -- -$TP 2>/dev/null
    pkill -u $(id -u) -f "vllm.entrypoints.openai.api_server --model $MODEL " 2>/dev/null
    exit 75
  fi
  sleep 30
done
wait $TP; rc=$?
log "trainpool_9b_orchard.sh rc $rc ($(tail -2 $OUT/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-300))"
exit $rc

#!/bin/bash
# early.sh (12-29): Part A's run_t1pubo.sh on the GPUs that 98zz_w1pub_9b leaves unused during its replay check; a step of its own inside the chain job.
# It ends its own processes as soon as that check ends, before the chain starts 98zz_w2opub_9b; that stage then goes on from the per-decision checkpoints.
# One writer: it does not start once 98zz_w2opub_9b has a START line, and stops when the three verify marks, T1PUBW_DONE, ABORTED or a new stage line appear.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; E=$R9/t1pubw_eval; L=$W/dopt_sft/LOG.txt; O=$R9/gst18_prep/a2/early.log
log() { echo "$(date '+%F %T') [early] $*" | tee -a $O; }
over() { { [ -e $E/state/verify_tlc17b.done ] && [ -e $E/state/verify_fcr1g17.done ] && [ -e $E/state/verify_cs3.done ]; } || [ -e $E/T1PUBW_DONE ] || [ -e $E/ABORTED ] \
         || ! tail -1 $L | grep -q 'stage 98zz_w1pub_9b START'; }
over && { log "the check has ended: nothing started"; exit 0; }
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)" -eq 0 ] || { log "GPUs in use: nothing started"; exit 0; }
(cd $R9/t1pubo && md5sum -c --quiet MD5_stage.txt) || { log "t1pubo fails MD5_stage.txt"; exit 1; }
mkdir -p $R9/t1pubo_eval
export WXU2_EARLY=1 SLURM_CPUS_ON_NODE=${SLURM_CPUS_ON_NODE:-64}
setsid env SLURM_JOB_ID=198051e bash $R9/t1pubo/run_t1pubo.sh > $R9/gst18_prep/a2/early_run.out 2>&1 &
EP=$!; log "run_t1pubo.sh pid $EP on $(hostname -s), step ${SLURM_JOB_ID:-?}.${SLURM_STEP_ID:-?}"
mine() { local p; for p in $(pgrep -u "$(id -u)"); do [ $p != $$ ] && [ $p != $BASHPID ] && tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "SLURM_JOB_ID=198051e" && echo $p; done; }
while kill -0 $EP 2>/dev/null && ! over; do sleep 2; done
if kill -0 $EP 2>/dev/null; then
  log "the check has ended: stopping this run"
  kill -TERM $EP; for p in $(mine); do tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q 'dopt.cli llm\|vllm.entrypoints\|VLLM' && kill -TERM $p; done
  for i in $(seq 1 12); do kill -0 $EP 2>/dev/null || break; sleep 2; done
  for p in $(mine); do kill -KILL $p 2>/dev/null; done
fi
sleep 1; log "ended; processes left: $(mine | wc -l)"

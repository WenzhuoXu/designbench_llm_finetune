#!/bin/bash
# Path stage 5 (imp1: circuits after feasibility; coordinator 12-16 00:30; analysis/training_path_20261215/PATH.md,
# "Stage 5"): the start, decided from files at the stage's first start. Run by stages/98h_imp1_9b.sh on the node's
# CPU; writes $RUN/START.env last (temp name + mv). A rerun without START.env decides again.
#   start = rs1k3's stop checkpoint, merged on rs1k3's own start (merged_t4d1pg36) into the stored directory
#           dopt_b1_9b/merged_rs1k3g<N> (MERGE.json, merged_rs1k3g<N>.SHA1SUMS), START_NAME rs1k3g<N>
#   unless (each read from files, the first that holds is the reason written):
#     a. stage 98f failed, rs1k3/DONE is missing, or rs1k3 has no checkpoint;
#     b. rs1k3 was not stopped by its progress rule: the last stop line of rs1k3/LOG.txt does not carry the rule's
#        "STOP (flat for two windows)" (a stop by rs1k3/STOP_REQUEST, which is how the think line ends a run);
#     c. stage 98g did not complete (no 98g_evalrs1k3_9b.done, no rs1k3_eval/meas/EVAL_DONE, or rs1k3_eval/STOP);
#     d. start_rule_imp1.py on 98g's files: T1pub (a) before both feasible of rs1k3 - its start
#        (rs1k3_eval/tables/pair3_rs1k3_vs_<start>_T1pub.json, mean over seeds, point estimate) below 0, or a held-out
#        think-budget rate of rs1k3 above .15 in T1pub, T4 or T3 (the families 98g measured), or a table / episode
#        folder missing;
#   then start = dopt_b1_9b/merged_t4d1pg36 (the fallback), START_NAME t4d1pg36.
# START.env: START_NAME, START_MODEL, START_RULE (checkpoint | fallback), START_REASON, and for stage 98i REF_NAME (=
# the start) with START_REF_<F> = the start's stored held-out episodes: of rs1k3 T1pub, T4, T3 from stage 98g; on the
# fallback of t4d1p T1pub and T3 from stage 98e and T4 from stage 98d. T2pub: rs1k3 has no stored T2pub episodes, so
# START_REF_T2pub = stage 98e's t4d1p T2pub episodes with T2PUB_REF_NAME=t4d1pg36 (on the fallback that is the start
# itself); stage 98i names that pairing in the T2pub table. A family whose folder does not hold the full set gets no
# line. The stage copies START.env to $RUN/START_USED.env; the decision is also appended to $RUN/LOG.txt and kept as
# $RUN/START_RULE.json (rule d).
# Exit codes: 0 START.env written (or there already); 4 start weights missing; 5 conversion, merge or SHA1SUMS of a
# checkpoint start failed (no fallback for a failed merge: the rule chose the checkpoint).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; I5=$R9/imp1_prep; RUN=${1:-$R9/imp1}
T=$R9/rs1k3; TE=$R9/rs1k3_eval; SD=${CHAIN_DIR:-$W/dopt_sft}/stages
FB=$R9/merged_t4d1pg36; FBA=t4d1p_qwen35_9b_g36; FBP=$R9/path_eval/meas/runs/sft; FB4=$R9/t4d1p_eval/meas/runs/sft
T2REF=$FBP/episodes_T2pub/$FBA; T2NAME=t4d1pg36   # stage 98e's t4d1p T2pub episodes
EV=$R9/rl9beval_orch/drc/rl9beval; PY=$W/envs/kshot/bin/python; CHE=$W/cache/home_r3b
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
ST=$RUN/START.env; J=${SLURM_JOB_ID:-x}
mkdir -p $RUN/logs
log() { echo "$(date '+%F %T') [b1] start rule: $*" | tee -a $RUN/LOG.txt; }
[ -s $ST ] && { echo "$ST exists: nothing to decide"; exit 0; }
N=$(tr -dc 0-9 < $T/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
TS=$(unset START_NAME; source $T/START_USED.env 2>/dev/null; echo "${START_NAME:-}")
TST=$(unset START_MODEL; source $T/START_USED.env 2>/dev/null; echo "${START_MODEL:-}")
A=rs1k3_qwen35_9b_g$N
WHY=""; fb() { [ -n "$WHY" ] || WHY="$*"; }
# a. rs1k3 ended, with a checkpoint
[ -e $SD/98f_rs1k3_9b.failed ] && fb "stage 98f failed (98f_rs1k3_9b.failed)"
[ -f $T/DONE ] || fb "rs1k3/DONE is missing: rs1k3 did not stop"
[ -n "$N" ] && [ "$N" -ge 1 ] || fb "rs1k3 has no checkpoint"
[ -n "$TS" ] && [ -n "$TST" ] || fb "rs1k3/START_USED.env does not name rs1k3's start"
# b. stopped by its progress rule
SL=$(grep -aE '\[b1\] (STOP: |B1 finished \(GPG\))' $T/LOG.txt 2>/dev/null | tail -n 1 | tr -d "'\"\`\$\\\\")
case "$SL" in
  *"STOP (flat for two windows)"*) : ;;
  *) fb "rs1k3 was not stopped by its progress rule (last stop line of rs1k3/LOG.txt: ${SL:0:220})" ;;
esac
# c. stage 98g completed
if [ -z "$WHY" ]; then
  [ -e $SD/98g_evalrs1k3_9b.done ] && [ -e $TE/meas/EVAL_DONE ] && [ ! -e $TE/STOP ] \
    || fb "stage 98g did not complete (98g_evalrs1k3_9b.done $( [ -e $SD/98g_evalrs1k3_9b.done ] && echo yes || echo no), rs1k3_eval/meas/EVAL_DONE $( [ -e $TE/meas/EVAL_DONE ] && echo yes || echo no), rs1k3_eval/STOP $( [ -e $TE/STOP ] && echo yes || echo no))"
fi
# d. 98g's T1pub table and its episodes
if [ -z "$WHY" ]; then
  python3 $I5/start_rule_imp1.py --pair $TE/tables/pair3_rs1k3_vs_${TS}_T1pub.json --arm rs1k3 --ref-label $TS --line 0.15 \
    --episodes T1pub=$TE/meas/runs/sft/episodes_T1pub/$A:12 T4=$TE/meas/runs/sft/episodes_T4/$A:30 T3=$TE/meas/runs/sft/episodes_T3/$A:30 \
    > $RUN/START_RULE.json.tmp 2> $RUN/logs/start_rule_$J.err && mv $RUN/START_RULE.json.tmp $RUN/START_RULE.json \
    || { fb "start_rule_imp1.py failed on stage 98g's files ($(tail -n 1 $RUN/logs/start_rule_$J.err | tr -d "'\"\`\$\\\\" | cut -c1-200))"; }
  if [ -z "$WHY" ]; then
    RSN=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(('' if d['use_checkpoint'] else 'NO ') + d['reason'])" $RUN/START_RULE.json | tr -d "'\"\`\$\\\\")
    case "$RSN" in "NO "*) fb "${RSN#NO }" ;; esac
  fi
fi
refline() {   # F DIR WANT: the line for START.env
  local n; n=$(ls $2/*.jsonl 2>/dev/null | wc -l)
  if [ "$n" -eq "$3" ]; then echo "START_REF_$1=$2"
  else echo "# START_REF_$1: $2 holds $n of $3 episodes; stage 98i measures the start on $1"; fi
}
if [ -z "$WHY" ]; then
  # ---- the checkpoint start: rs1k3 step N converted (stage 98g's copy when there) and merged on rs1k3's start
  [ -s $TST/MERGE.json ] || { log "ABORT: rs1k3's start '$TST' (rs1k3/START_USED.env) has no MERGE.json"; exit 4; }
  AC=$T/ckpt_gpg/global_step_$N/actor; MERGED=$R9/merged_rs1k3g$N
  AD=$TE/adapter_step$N
  if [ ! -s $AD/adapter_model.safetensors ]; then
    AD=$RUN/start_adapter_rs1k3g$N
    [ -s $AD/adapter_model.safetensors ] || env $PYHOME $PY -I $EV/src/convert_verl_lora.py $AC $AD --base $TST > $RUN/logs/convert_start_$J.log 2>&1
    [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion of $AC failed ($(grep -v DeviceMesh $RUN/logs/convert_start_$J.log | tail -n 2 | tr '\n' ' ' | cut -c1-300))"; exit 5; }
  fi
  ASHA=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
  if ! { [ -s $MERGED/MERGE.json ] && grep -q "${ASHA:0:12}" $MERGED/MERGE.json; }; then
    [ ! -e $MERGED ] || { log "ABORT: $MERGED exists without a MERGE.json of adapter ${ASHA:0:12}"; exit 5; }
    rm -rf $MERGED.tmp
    MC="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $TST --adapter $AD --out $MERGED.tmp --expect-modules 248"
    log "merging rs1k3 step $N ($AD, sha1 ${ASHA:0:12}) on $TST into $MERGED"
    bash -c "$MC --dry-run && exec $MC" > $RUN/logs/merge_start_$J.log 2>&1 \
      && [ -s $MERGED.tmp/MERGE.json ] && grep -q "${ASHA:0:12}" $MERGED.tmp/MERGE.json && mv $MERGED.tmp $MERGED \
      || { log "ABORT: merge failed ($(tail -n 2 $RUN/logs/merge_start_$J.log | tr '\n' ' ' | cut -c1-300))"; exit 5; }
  fi
  if [ ! -s $MERGED.SHA1SUMS ]; then
    python3 -c '
import hashlib, json, os, sys
m, out = sys.argv[1], sys.argv[2]
sh = json.load(open(os.path.join(m, "MERGE.json")))["shards"]
def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
names = sorted(os.listdir(m))
assert len(sh) == 4 and all(n in names for n in sh), sh
open(out, "w").write("".join("%s  ./%s\n" % (sh[n] if n in sh else sha1(os.path.join(m, n)), n) for n in names))' \
      $MERGED $MERGED.SHA1SUMS.tmp && [ "$(wc -l < $MERGED.SHA1SUMS.tmp)" -eq 17 ] && mv $MERGED.SHA1SUMS.tmp $MERGED.SHA1SUMS \
      || { log "ABORT: $MERGED.SHA1SUMS not written"; exit 5; }
  fi
  NAME=rs1k3g$N; MODEL=$MERGED; RULE=checkpoint
  REASON="rs1k3 stopped by its progress rule at update $N; stage 98g: $RSN"
  NOTE="# rs1k3 step $N (rs1k3/ckpt_gpg/global_step_$N/actor; adapter $AD sha1 $ASHA) merged on $TST, 248 modules"
  R1=$(refline T1pub $TE/meas/runs/sft/episodes_T1pub/$A 12); R4=$(refline T4 $TE/meas/runs/sft/episodes_T4/$A 30)
  R3=$(refline T3 $TE/meas/runs/sft/episodes_T3/$A 30)
else
  [ -s $FB/MERGE.json ] || { log "ABORT: the fallback start $FB has no MERGE.json"; exit 4; }
  NAME=t4d1pg36; MODEL=$FB; RULE=fallback; REASON="$WHY"
  NOTE="# t4d1p step 36 merged on rs1k2 step 17 (the start of rs1k3 itself)"
  R1=$(refline T1pub $FBP/episodes_T1pub/$FBA 12); R4=$(refline T4 $FB4/episodes_T4/$FBA 30); R3=$(refline T3 $FBP/episodes_T3/$FBA 30)
fi
R2=$(refline T2pub $T2REF 30)
REASON=$(printf '%s' "$REASON" | tr -d "'\"\`\$\\\\" | tr '\n' ' ')   # one line, safe inside the single quotes below
{ echo "# imp1 (path stage 5: circuits after feasibility) start + fresh LoRA, decided $(date '+%F %T') on $(hostname -s) by imp1_prep/decide_start_imp1.sh"
  echo "# rule: rs1k3's stop checkpoint merged on its start, unless rs1k3 was ended otherwise than by its progress rule,"
  echo "# stage 98g did not complete, T1pub (a) of rs1k3 - its start is below 0, or a held-out think-budget rate of rs1k3"
  echo "# is above .15 in a family 98g measured; then merged_t4d1pg36. The KL reference pass is START_MODEL."
  echo "$NOTE"
  echo "START_NAME=$NAME"
  echo "START_MODEL=$MODEL"
  echo "START_RULE=$RULE"
  echo "START_REASON='$REASON'"
  echo "# for stage 98i: the tables pair imp1 with its actual start's stored held-out episodes; T2pub with T2PUB_REF_NAME's"
  echo "REF_NAME=$NAME"
  echo "$R1"; echo "$R4"; echo "$R3"; echo "$R2"; echo "T2PUB_REF_NAME=$T2NAME"
} > $ST.tmp && bash -n $ST.tmp && mv $ST.tmp $ST || { log "ABORT: $ST not written"; exit 5; }
log "start = $NAME ($MODEL), $RULE: $REASON"
exit 0

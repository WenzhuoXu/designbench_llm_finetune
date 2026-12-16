#!/bin/bash
# Path stage 4 (rs1k3 = the rs1k repair RL, second pass): the start, decided from files at the stage's first start
# (coordinator 12-15 19:20; analysis/training_path_20261215/PATH.md, "Second pass"). Run by stages/98f_rs1k3_9b.sh on
# the node's CPU; writes $RUN/START.env last (temp name + mv). A rerun without START.env decides again.
#   start = t4d1p's stop checkpoint, merged on t4d1p's own start (merged_rs1k2g17) into the stored directory
#           dopt_b1_9b/merged_t4d1pg<N> (MERGE.json, merged_t4d1pg<N>.SHA1SUMS), START_NAME t4d1pg<N>
#   unless (each read from files, the first that holds is the reason written):
#     a. stage 98c failed, t4d1p/DONE is missing, or t4d1p has no checkpoint;
#     b. t4d1p was not stopped by its progress rule: the last stop line of t4d1p/LOG.txt does not carry the rule's
#        "STOP (flat for two windows)" (a stop by t4d1p/STOP_REQUEST, which is how the think line ends a run);
#     c. stage 98d did not complete (no 98d_evalt4d1p_9b.done, no t4d1p_eval/meas/EVAL_DONE, or t4d1p_eval/STOP);
#     d. start_rule_rs1k3.py: T4 (b) after both feasible of t4d1p - its start (stage 98d's
#        t4d1p_eval/tables/target_t4d1pg<N>_vs_<start>.json, stage S_40 part (b), point estimate) below 0, or a
#        held-out think-budget rate of t4d1p above .15 in a family measured (98d's T4; 98e's T1pub, T3, T2pub where
#        path_eval holds the family's full episode set), or 98d's table / T4 episodes missing;
#   then start = dopt_b1_9b/merged_rs1k2g17 (the fallback), START_NAME rs1k2g17.
# START.env: START_NAME, START_MODEL, START_RULE (checkpoint | fallback), START_REASON, and for stage 98g REF_NAME (=
# the start) with START_REF_<F> = the start's stored held-out episodes: of t4d1p T4 from stage 98d, T1pub and T3 from
# stage 98e; on the fallback rs1k2 step 17's from rs1k2_eval. A family whose folder does not hold the full set gets no
# line, and stage 98g then measures the start on it (the 98b form's own provision). The stage copies START.env to
# $RUN/START_USED.env. The decision is also appended to $RUN/LOG.txt and kept as $RUN/START_RULE.json (rule d).
# Exit codes: 0 START.env written (or there already); 4 start weights missing; 5 conversion, merge or SHA1SUMS of a
# checkpoint start failed (no fallback for a failed merge: the rule chose the checkpoint).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; K3=$R9/rs1k3_prep; RUN=${1:-$R9/rs1k3}
T=$R9/t4d1p; TE=$R9/t4d1p_eval; PE=$R9/path_eval; SD=${CHAIN_DIR:-$W/dopt_sft}/stages
FB=$R9/merged_rs1k2g17; FBX=$R9/rs1k2_eval/meas/runs/sft; FBA=rs1k2_qwen35_9b_g17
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
A=t4d1p_qwen35_9b_g$N
WHY=""; fb() { [ -n "$WHY" ] || WHY="$*"; }
# a. t4d1p ended, with a checkpoint
[ -e $SD/98c_t4d1p_9b.failed ] && fb "stage 98c failed (98c_t4d1p_9b.failed)"
[ -f $T/DONE ] || fb "t4d1p/DONE is missing: t4d1p did not stop"
[ -n "$N" ] && [ "$N" -ge 1 ] || fb "t4d1p has no checkpoint"
[ -n "$TS" ] && [ -n "$TST" ] || fb "t4d1p/START_USED.env does not name t4d1p's start"
# b. stopped by its progress rule
SL=$(grep -aE '\[b1\] (STOP: |B1 finished \(GPG\))' $T/LOG.txt 2>/dev/null | tail -n 1 | tr -d "'\"\`\$\\\\")
case "$SL" in
  *"STOP (flat for two windows)"*) : ;;
  *) fb "t4d1p was not stopped by its progress rule (last stop line of t4d1p/LOG.txt: ${SL:0:220})" ;;
esac
# c. stage 98d completed
if [ -z "$WHY" ]; then
  [ -e $SD/98d_evalt4d1p_9b.done ] && [ -e $TE/meas/EVAL_DONE ] && [ ! -e $TE/STOP ] \
    || fb "stage 98d did not complete (98d_evalt4d1p_9b.done $( [ -e $SD/98d_evalt4d1p_9b.done ] && echo yes || echo no), t4d1p_eval/meas/EVAL_DONE $( [ -e $TE/meas/EVAL_DONE ] && echo yes || echo no), t4d1p_eval/STOP $( [ -e $TE/STOP ] && echo yes || echo no))"
fi
# d. 98d's table, 98d's and 98e's episodes
if [ -z "$WHY" ]; then
  python3 $K3/start_rule_rs1k3.py --target $TE/tables/target_t4d1pg${N}_vs_$TS.json --line 0.15 \
    --episodes T4=$TE/meas/runs/sft/episodes_T4/$A:30 \
    --optional T1pub=$PE/meas/runs/sft/episodes_T1pub/$A:12 T3=$PE/meas/runs/sft/episodes_T3/$A:30 T2pub=$PE/meas/runs/sft/episodes_T2pub/$A:30 \
    > $RUN/START_RULE.json.tmp 2> $RUN/logs/start_rule_$J.err && mv $RUN/START_RULE.json.tmp $RUN/START_RULE.json \
    || { fb "start_rule_rs1k3.py failed on stage 98d's files ($(tail -n 1 $RUN/logs/start_rule_$J.err | tr -d "'\"\`\$\\\\" | cut -c1-200))"; }
  if [ -z "$WHY" ]; then
    RSN=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(('' if d['use_checkpoint'] else 'NO ') + d['reason'])" $RUN/START_RULE.json | tr -d "'\"\`\$\\\\")
    case "$RSN" in "NO "*) fb "${RSN#NO }" ;; esac
  fi
fi
refline() {   # F DIR WANT: the line for START.env
  local n; n=$(ls $2/*.jsonl 2>/dev/null | wc -l)
  if [ "$n" -eq "$3" ]; then echo "START_REF_$1=$2"
  else echo "# START_REF_$1: $2 holds $n of $3 episodes; stage 98g measures the start on $1"; fi
}
if [ -z "$WHY" ]; then
  # ---- the checkpoint start: t4d1p step N converted (stage 98d's or 98e's copy when there) and merged on t4d1p's start
  [ -s $TST/MERGE.json ] || { log "ABORT: t4d1p's start '$TST' (t4d1p/START_USED.env) has no MERGE.json"; exit 4; }
  AC=$T/ckpt_gpg/global_step_$N/actor; MERGED=$R9/merged_t4d1pg$N
  AD=$TE/adapter_step$N; [ -s $AD/adapter_model.safetensors ] || AD=$PE/adapter_step$N
  if [ ! -s $AD/adapter_model.safetensors ]; then
    AD=$RUN/start_adapter_t4d1pg$N
    [ -s $AD/adapter_model.safetensors ] || env $PYHOME $PY -I $EV/src/convert_verl_lora.py $AC $AD --base $TST > $RUN/logs/convert_start_$J.log 2>&1
    [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion of $AC failed ($(grep -v DeviceMesh $RUN/logs/convert_start_$J.log | tail -n 2 | tr '\n' ' ' | cut -c1-300))"; exit 5; }
  fi
  ASHA=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
  if ! { [ -s $MERGED/MERGE.json ] && grep -q "${ASHA:0:12}" $MERGED/MERGE.json; }; then
    [ ! -e $MERGED ] || { log "ABORT: $MERGED exists without a MERGE.json of adapter ${ASHA:0:12}"; exit 5; }
    rm -rf $MERGED.tmp
    MC="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $TST --adapter $AD --out $MERGED.tmp --expect-modules 248"
    log "merging t4d1p step $N ($AD, sha1 ${ASHA:0:12}) on $TST into $MERGED"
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
  NAME=t4d1pg$N; MODEL=$MERGED; RULE=checkpoint
  REASON="t4d1p stopped by its progress rule at update $N; stages 98d and 98e: $RSN"
  NOTE="# t4d1p step $N (t4d1p/ckpt_gpg/global_step_$N/actor; adapter $AD sha1 $ASHA) merged on $TST, 248 modules"
  R1=$(refline T1pub $PE/meas/runs/sft/episodes_T1pub/$A 12); R4=$(refline T4 $TE/meas/runs/sft/episodes_T4/$A 30)
  R3=$(refline T3 $PE/meas/runs/sft/episodes_T3/$A 30)
else
  [ -s $FB/MERGE.json ] || { log "ABORT: the fallback start $FB has no MERGE.json"; exit 4; }
  NAME=rs1k2g17; MODEL=$FB; RULE=fallback; REASON="$WHY"
  NOTE="# rs1k2 step 17 merged on lab27 step 8 (the start of t4d1p itself)"
  R1=$(refline T1pub $FBX/episodes_T1pub/$FBA 12); R4=$(refline T4 $FBX/episodes_T4/$FBA 30); R3=$(refline T3 $FBX/episodes_T3/$FBA 30)
fi
REASON=$(printf '%s' "$REASON" | tr -d "'\"\`\$\\\\" | tr '\n' ' ')   # one line, safe inside the single quotes below
{ echo "# rs1k3 (path stage 4: rs1k repair RL, second pass) start + fresh LoRA, decided $(date '+%F %T') on $(hostname -s) by rs1k3_prep/decide_start_rs1k3.sh"
  echo "# rule: t4d1p's stop checkpoint merged on its start, unless t4d1p was ended otherwise than by its progress rule,"
  echo "# stage 98d did not complete, T4 (b) of t4d1p - its start is below 0, or a held-out think-budget rate of t4d1p is"
  echo "# above .15 in a family measured; then merged_rs1k2g17. The KL reference pass is START_MODEL."
  echo "$NOTE"
  echo "START_NAME=$NAME"
  echo "START_MODEL=$MODEL"
  echo "START_RULE=$RULE"
  echo "START_REASON='$REASON'"
  echo "# for stage 98g: the main tables pair rs1k3 with its actual start's stored held-out episodes"
  echo "REF_NAME=$NAME"
  echo "$R1"; echo "$R4"; echo "$R3"
} > $ST.tmp && bash -n $ST.tmp && mv $ST.tmp $ST || { log "ABORT: $ST not written"; exit 5; }
log "start = $NAME ($MODEL), $RULE: $REASON"
exit 0

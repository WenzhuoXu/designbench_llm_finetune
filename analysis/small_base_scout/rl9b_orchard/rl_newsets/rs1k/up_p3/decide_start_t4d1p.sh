#!/bin/bash
# Path stage 3 (t4d1p = t4d1 from path stage 2): the start, decided from files at the stage's first start (coordinator
# 12-15 09:30; analysis/training_path_20261215/PATH.md). Run by stages/98c_t4d1p_9b.sh on the node's CPU; writes
# $RUN/START.env last (temp name + mv). A rerun without START.env decides again.
#   start = the rs1k2 checkpoint the flat-progress rule stopped at, merged on rs1k2's own start (merged_lab27s8) into the
#           stored directory dopt_b1_9b/merged_rs1k2g<N> (MERGE.json, merged_rs1k2g<N>.SHA1SUMS), START_NAME rs1k2g<N>
#   unless (each read from files, the first that holds is the reason written):
#     a. stage 98a failed, rs1k2/DONE is missing, or rs1k2 has no checkpoint;
#     b. rs1k2 was not stopped by the flat-progress rule: the last stop line of rs1k2/LOG.txt does not carry the
#        rule's "STOP (flat for two windows)" (a stop by rs1k2/STOP_REQUEST, which is how the think line ends a run);
#     c. stage 98b did not complete (no 98b_evalrs1k2_9b.done, no rs1k2_eval/meas/EVAL_DONE, or rs1k2_eval/STOP);
#     d. start_rule_t4d1p.py on 98b's files: T1pub (a) of rs1k2 - lab27 step 8 below 0 (point estimate), or the
#        held-out think-budget rate of rs1k2 above .15 in T1pub, T4 or T3, or a table / episode folder missing;
#   then start = lab27 step 8, dopt_b1_9b/merged_lab27s8 (the fallback), START_NAME lab27s8.
# START.env: START_NAME, START_MODEL, START_RULE (checkpoint | fallback), START_REASON, START_REF_T4 (the start's
# stored held-out T4 episodes, for stage 98d: stage 98b's rs1k2 episodes, or step 8's from drc in
# rs1_prep/start_ref/lab27s8/T4). The stage copies it to $RUN/START_USED.env. The decision is also appended to
# $RUN/LOG.txt and kept as $RUN/START_RULE.json (rule d's numbers).
# Exit codes: 0 START.env written (or there already); 4 rs1k2's start or checkpoint files; 5 conversion, merge or
# SHA1SUMS of a checkpoint start failed (no fallback for a failed merge: the rule chose the checkpoint).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; PP=$R9/t4d1p_prep; RUN=${1:-$R9/t4d1p}
K=$R9/rs1k2; KE=$R9/rs1k2_eval; SD=${CHAIN_DIR:-$W/dopt_sft}/stages
S8=$R9/merged_lab27s8; S8REF=$R9/rs1_prep/start_ref/lab27s8/T4
EV=$R9/rl9beval_orch/drc/rl9beval; PY=$W/envs/kshot/bin/python; CHE=$W/cache/home_r3b
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
ST=$RUN/START.env; J=${SLURM_JOB_ID:-x}
mkdir -p $RUN/logs
log() { echo "$(date '+%F %T') [b1] start rule: $*" | tee -a $RUN/LOG.txt; }
[ -s $ST ] && { echo "$ST exists: nothing to decide"; exit 0; }
N=$(tr -dc 0-9 < $K/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
WHY=""; fb() { [ -n "$WHY" ] || WHY="$*"; }
# a. rs1k2 ended, with a checkpoint
[ -e $SD/98a_rs1k2_9b.failed ] && fb "stage 98a failed (98a_rs1k2_9b.failed)"
[ -f $K/DONE ] || fb "rs1k2/DONE is missing: rs1k2 did not stop"
[ -n "$N" ] && [ "$N" -ge 1 ] || fb "rs1k2 has no checkpoint"
# b. stopped by the flat-progress rule
SL=$(grep -aE '\[b1\] (STOP: |B1 finished \(GPG\))' $K/LOG.txt 2>/dev/null | tail -n 1 | tr -d "'\"\`\$\\\\")
case "$SL" in
  *"STOP (flat for two windows)"*) : ;;
  *) fb "rs1k2 was not stopped by the flat-progress rule (last stop line of rs1k2/LOG.txt: ${SL:0:220})" ;;
esac
# c. stage 98b completed
if [ -z "$WHY" ]; then
  [ -e $SD/98b_evalrs1k2_9b.done ] && [ -e $KE/meas/EVAL_DONE ] && [ ! -e $KE/STOP ] \
    || fb "stage 98b did not complete (98b_evalrs1k2_9b.done $( [ -e $SD/98b_evalrs1k2_9b.done ] && echo yes || echo no), rs1k2_eval/meas/EVAL_DONE $( [ -e $KE/meas/EVAL_DONE ] && echo yes || echo no), rs1k2_eval/STOP $( [ -e $KE/STOP ] && echo yes || echo no))"
fi
# d. 98b's table and episodes
if [ -z "$WHY" ]; then
  X=$KE/meas/runs/sft; A=rs1k2_qwen35_9b_g$N
  python3 $PP/start_rule_t4d1p.py --pair $KE/tables/pair3_rs1k2_vs_lab27s8_T1pub.json --arm rs1k2 --line 0.15 \
    --episodes T1pub=$X/episodes_T1pub/$A:12 T4=$X/episodes_T4/$A:30 T3=$X/episodes_T3/$A:30 \
    > $RUN/START_RULE.json.tmp 2> $RUN/logs/start_rule_$J.err && mv $RUN/START_RULE.json.tmp $RUN/START_RULE.json \
    || { fb "start_rule_t4d1p.py failed on stage 98b's files ($(tail -n 1 $RUN/logs/start_rule_$J.err | tr -d "'\"\`\$\\\\" | cut -c1-200))"; }
  if [ -z "$WHY" ]; then
    RSN=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(('' if d['use_checkpoint'] else 'NO ') + d['reason'])" $RUN/START_RULE.json | tr -d "'\"\`\$\\\\")
    case "$RSN" in "NO "*) fb "${RSN#NO }" ;; esac
  fi
fi
if [ -z "$WHY" ]; then
  # ---- the checkpoint start: rs1k2 step N converted (stage 98b's copy when there) and merged on rs1k2's start
  KST=$(unset START_MODEL; source $K/START_USED.env; echo "${START_MODEL:-}")
  [ -n "$KST" ] && [ -s $KST/MERGE.json ] || { log "ABORT: rs1k2's start '$KST' (rs1k2/START_USED.env) has no MERGE.json"; exit 4; }
  AC=$K/ckpt_gpg/global_step_$N/actor; AD=$KE/adapter_step$N; MERGED=$R9/merged_rs1k2g$N
  if [ ! -s $AD/adapter_model.safetensors ]; then
    AD=$RUN/start_adapter_rs1k2g$N
    [ -s $AD/adapter_model.safetensors ] || env $PYHOME $PY -I $EV/src/convert_verl_lora.py $AC $AD --base $KST > $RUN/logs/convert_start_$J.log 2>&1
    [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion of $AC failed ($(grep -v DeviceMesh $RUN/logs/convert_start_$J.log | tail -n 2 | tr '\n' ' ' | cut -c1-300))"; exit 5; }
  fi
  ASHA=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
  if ! { [ -s $MERGED/MERGE.json ] && grep -q "${ASHA:0:12}" $MERGED/MERGE.json; }; then
    [ ! -e $MERGED ] || { log "ABORT: $MERGED exists without a MERGE.json of adapter ${ASHA:0:12}"; exit 5; }
    rm -rf $MERGED.tmp
    MC="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $KST --adapter $AD --out $MERGED --expect-modules 248"
    log "merging rs1k2 step $N ($AD, sha1 ${ASHA:0:12}) on $KST into $MERGED"
    bash -c "$MC --dry-run && exec $MC" > $RUN/logs/merge_start_$J.log 2>&1 \
      && [ -s $MERGED/MERGE.json ] && grep -q "${ASHA:0:12}" $MERGED/MERGE.json \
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
  NAME=rs1k2g$N; MODEL=$MERGED; RULE=checkpoint; REF=$KE/meas/runs/sft/episodes_T4/rs1k2_qwen35_9b_g$N
  REASON="rs1k2 stopped by the flat-progress rule at update $N; stage 98b: $RSN"
  NOTE="# rs1k2 step $N (rs1k2/ckpt_gpg/global_step_$N/actor; adapter $AD sha1 $ASHA) merged on $KST, 248 modules"
else
  [ -s $S8/MERGE.json ] || { log "ABORT: the fallback start $S8 has no MERGE.json"; exit 4; }
  NAME=lab27s8; MODEL=$S8; RULE=fallback; REF=$S8REF; REASON="$WHY"
  NOTE="# lab27 step 8 (the Orchard fit) merged on Qwen3.5-9B, the start of rs1k2 itself"
fi
{ echo "# t4d1p (path stage 3) start + fresh LoRA, decided $(date '+%F %T') on $(hostname -s) by t4d1p_prep/decide_start_t4d1p.sh"
  echo "# rule: the rs1k2 checkpoint its flat-progress rule stopped at, unless rs1k2 was ended otherwise, stage 98b did not"
  echo "# complete, T1pub (a) of rs1k2 - lab27 step 8 is below 0, or a held-out think-budget rate of rs1k2 is above .15;"
  echo "# then lab27 step 8 (merged_lab27s8). The KL reference pass is START_MODEL."
  echo "$NOTE"
  echo "START_NAME=$NAME"
  echo "START_MODEL=$MODEL"
  echo "START_RULE=$RULE"
  echo "START_REASON='$REASON'"
  echo "# for stage 98d: the start's stored held-out T4 episodes (30 files)"
  echo "START_REF_T4=$REF"
} > $ST.tmp && bash -n $ST.tmp && mv $ST.tmp $ST || { log "ABORT: $ST not written"; exit 5; }
log "start = $NAME ($MODEL), $RULE: $REASON"
exit 0

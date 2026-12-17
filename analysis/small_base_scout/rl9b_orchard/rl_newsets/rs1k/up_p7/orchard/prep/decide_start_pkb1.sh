#!/bin/bash
# Path stage 6 (pkb1; coordinator 12-17 00:30, analysis/training_path_20261215/STAGE6_GEMINI.md section 3 with PATH.md
# block "Stage 6 (pkb1), settled 12-17 00:30"): start, variant and shifts, decided from files at the stage's first
# start. Run by stages/98j_pkb1_9b.sh on the node's CPU; writes $RUN/START_RULE.json, $RUN/VARIANT.yaml and last
# $RUN/START.env (temp name + mv). A rerun without START.env decides again.
#   start = imp1's stop checkpoint (stage 5, run dir dopt_b1_9b/imp1, stages 98h_imp1 + 98h_imp1d), merged on imp1's
#           own start (merged_rs1k3g26) into dopt_b1_9b/merged_imp1g<N> (MERGE.json, merged_imp1g<N>.SHA1SUMS),
#           START_NAME imp1g<N>, variant and shifts by start_rule_pkb1.py
#   unless (the first that holds is the reason written):
#     a. stage 98h_imp1d failed, imp1/DONE is missing, imp1 has no checkpoint, or imp1 was not stopped by its progress
#        rule (the last stop line of imp1/LOG.txt does not carry "STOP (flat for two windows)");
#     b. stage 98i did not complete (no 98i_evalimp1_9b.done, no imp1_eval/meas/EVAL_DONE, or imp1_eval/STOP);
#     c-e. start_rule_pkb1.py on 98i's tables: T1pub (b) < 0, a held-out think-budget rate > .15, T4 < -2 se, or a table /
#        episode folder missing;
#   then start = dopt_b1_9b/merged_rs1k3g26 (imp1's start), variant B, no shifts.
# START.env: START_NAME, START_MODEL, START_RULE (checkpoint | fallback), START_REASON, VARIANT, SHIFTS, and for stage
# 98k REF_NAME (= the start) with START_REF_<F> = the start's stored held-out episodes (checkpoint: stage 98i's imp1
# episodes of all four families; fallback: rs1k3g26's of stage 98g, T2pub of t4d1pg36 from stage 98e, as imp1's own
# START_USED.env names them) and T2PUB_REF_NAME.
# Exit codes: 0 written (or there already); 4 start weights missing; 5 conversion, merge or SHA1SUMS of a checkpoint
# start failed (no fallback for a failed merge: the rule chose the checkpoint).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; PK=$R9/pkb1_prep; RUN=${1:-$R9/pkb1}
T=$R9/imp1; TE=$R9/imp1_eval; SD=${CHAIN_DIR:-$W/dopt_sft}/stages
EV=$R9/rl9beval_orch/drc/rl9beval; PY=$W/envs/kshot/bin/python; CHE=$W/cache/home_r3b
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
ST=$RUN/START.env; J=${SLURM_JOB_ID:-x}
mkdir -p $RUN/logs
log() { echo "$(date '+%F %T') [b1] start rule: $*" | tee -a $RUN/LOG.txt; }
[ -s $ST ] && { echo "$ST exists: nothing to decide"; exit 0; }
N=$(tr -dc 0-9 < $T/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
# imp1's start and its reference lines (merged_rs1k3g26; 98g's rs1k3g26 episodes; 98e's t4d1pg36 T2pub episodes)
eval "$(unset START_NAME START_MODEL REF_NAME START_REF_T1pub START_REF_T4 START_REF_T3 START_REF_T2pub T2PUB_REF_NAME
  source $T/START_USED.env 2>/dev/null
  printf 'TS=%q TST=%q FR1=%q FR4=%q FR3=%q FR2=%q T2N=%q\n' "${START_NAME:-}" "${START_MODEL:-}" "${START_REF_T1pub:-}" \
    "${START_REF_T4:-}" "${START_REF_T3:-}" "${START_REF_T2pub:-}" "${T2PUB_REF_NAME:-}")"
A=imp1_qwen35_9b_g$N
WHY=""; fb() { [ -n "$WHY" ] || WHY="$*"; }
[ "$TS" = rs1k3g26 ] && [ -s "$TST/MERGE.json" ] || { log "ABORT: imp1/START_USED.env names '$TS' ($TST), not rs1k3g26 with a MERGE.json"; exit 4; }
# a. imp1 ended by its progress rule, with a checkpoint
[ -e $SD/98h_imp1d_9b.failed ] && fb "stage 98h_imp1d failed (98h_imp1d_9b.failed)"
[ -f $T/DONE ] || fb "imp1/DONE is missing: imp1 did not stop"
[ -n "$N" ] && [ "$N" -ge 1 ] || fb "imp1 has no checkpoint"
SL=$(grep -aE '\[b1\] (STOP: |B1 finished \(GPG\))' $T/LOG.txt 2>/dev/null | tail -n 1 | tr -d "'\"\`\$\\\\")
case "$SL" in
  *"STOP (flat for two windows)"*) : ;;
  *) fb "imp1 was not stopped by its progress rule (last stop line of imp1/LOG.txt: ${SL:0:220})" ;;
esac
# b. stage 98i completed
if [ -z "$WHY" ]; then
  [ -e $SD/98i_evalimp1_9b.done ] && [ -e $TE/meas/EVAL_DONE ] && [ ! -e $TE/STOP ] \
    || fb "stage 98i did not complete (98i_evalimp1_9b.done $( [ -e $SD/98i_evalimp1_9b.done ] && echo yes || echo no), imp1_eval/meas/EVAL_DONE $( [ -e $TE/meas/EVAL_DONE ] && echo yes || echo no), imp1_eval/STOP $( [ -e $TE/STOP ] && echo yes || echo no))"
fi
VAR=B; SHIFTS=""; NOTAPP=""
# c-e. 98i's tables and imp1's held-out episodes
if [ -z "$WHY" ]; then
  E=$TE/meas/runs/sft
  python3 $PK/start_rule_pkb1.py --tables $TE/tables --ref $TS --t2-ref ${T2N:-t4d1pg36} --arm imp1 --line 0.15 \
    --episodes T1pub=$E/episodes_T1pub/$A:12 T4=$E/episodes_T4/$A:30 T3=$E/episodes_T3/$A:30 T2pub=$E/episodes_T2pub/$A:30 \
    > $RUN/START_RULE.json.tmp 2> $RUN/logs/start_rule_$J.err && mv $RUN/START_RULE.json.tmp $RUN/START_RULE.json \
    || fb "start_rule_pkb1.py failed on stage 98i's files ($(tail -n 1 $RUN/logs/start_rule_$J.err | tr -d "'\"\`\$\\\\" | cut -c1-200))"
  if [ -z "$WHY" ]; then
    eval "$(python3 -c "
import json, shlex, sys
d = json.load(open(sys.argv[1]))
print('RSN=%s VAR=%s SHIFTS=%s NOTAPP=%s USE=%s' % (shlex.quote(d['reason'].replace(\"'\", '')), d['variant'],
      shlex.quote(' '.join(d['shifts'])), shlex.quote(' '.join(d['shifts_not_applied'])), int(d['use_checkpoint'])))" $RUN/START_RULE.json)"
    [ "${USE:-0}" = 1 ] || { fb "$RSN"; VAR=B; SHIFTS=""; NOTAPP=""; }
  fi
fi
refline() {   # F DIR WANT: the line for START.env
  local n; n=$(ls $2/*.jsonl 2>/dev/null | wc -l)
  if [ "$n" -eq "$3" ]; then echo "START_REF_$1=$2"
  else echo "# START_REF_$1: $2 holds $n of $3 episodes; stage 98k measures the start on $1"; fi
}
if [ -z "$WHY" ]; then
  # ---- the checkpoint start: imp1 step N (stage 98i's converted adapter when there) merged on imp1's start
  AC=$T/ckpt_gpg/global_step_$N/actor; MERGED=$R9/merged_imp1g$N
  AD=$TE/adapter_step$N
  if [ ! -s $AD/adapter_model.safetensors ]; then
    AD=$RUN/start_adapter_imp1g$N
    [ -s $AD/adapter_model.safetensors ] || env $PYHOME $PY -I $EV/src/convert_verl_lora.py $AC $AD --base $TST > $RUN/logs/convert_start_$J.log 2>&1
    [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion of $AC failed ($(grep -v DeviceMesh $RUN/logs/convert_start_$J.log | tail -n 2 | tr '\n' ' ' | cut -c1-300))"; exit 5; }
  fi
  ASHA=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
  if ! { [ -s $MERGED/MERGE.json ] && grep -q "${ASHA:0:12}" $MERGED/MERGE.json; }; then
    [ ! -e $MERGED ] || { log "ABORT: $MERGED exists without a MERGE.json of adapter ${ASHA:0:12}"; exit 5; }
    rm -rf $MERGED.tmp
    MC="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $TST --adapter $AD --out $MERGED.tmp --expect-modules 248"
    log "merging imp1 step $N ($AD, sha1 ${ASHA:0:12}) on $TST into $MERGED"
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
  NAME=imp1g$N; MODEL=$MERGED; RULE=checkpoint
  REASON="imp1 stopped by its progress rule at update $N; stage 98i: $RSN"
  NOTE="# imp1 step $N (imp1/ckpt_gpg/global_step_$N/actor; adapter $AD sha1 $ASHA) merged on $TST, 248 modules"
  R1=$(refline T1pub $E/episodes_T1pub/$A 12); R4=$(refline T4 $E/episodes_T4/$A 30)
  R3=$(refline T3 $E/episodes_T3/$A 30); R2=$(refline T2pub $E/episodes_T2pub/$A 30); T2NAME=$NAME
else
  [ -s $TST/MERGE.json ] || { log "ABORT: the fallback start $TST has no MERGE.json"; exit 4; }
  NAME=$TS; MODEL=$TST; RULE=fallback; REASON="$WHY"; VAR=B; SHIFTS=""; NOTAPP=""
  NOTE="# imp1's own start (rs1k3 step 26 merged on t4d1pg36)"
  [ -s $RUN/START_RULE.json ] || python3 -c "import json,sys; print(json.dumps({'use_checkpoint': False, 'reason': sys.argv[1], 'variant': 'B', 'shifts': [], 'shifts_not_applied': []}))" "$WHY" > $RUN/START_RULE.json
  R1=$(refline T1pub "$FR1" 12); R4=$(refline T4 "$FR4" 30); R3=$(refline T3 "$FR3" 30); R2=$(refline T2pub "$FR2" 30)
  T2NAME=${T2N:-t4d1pg36}
fi
REASON=$(printf '%s' "$REASON" | tr -d "'\"\`\$\\\\" | tr '\n' ' ')   # one line, safe inside the single quotes below
{ echo "variant: $VAR"
  echo "lead: $([ $VAR = A ] && echo 'T4|improve' || echo 'T1pub|improve')"
  echo "shifts: [$(echo $SHIFTS | sed 's/ /, /g')]"
  echo "shifts_not_applied: [$(echo $NOTAPP | sed 's/ /, /g')]"
  echo "start: $NAME"
  echo "rule: $RULE"
} > $RUN/VARIANT.yaml.tmp && mv $RUN/VARIANT.yaml.tmp $RUN/VARIANT.yaml || { log "ABORT: VARIANT.yaml not written"; exit 5; }
{ echo "# pkb1 (path stage 6: pass@K basin-jump RL) start + fresh LoRA, decided $(date '+%F %T') on $(hostname -s) by pkb1_prep/decide_start_pkb1.sh"
  echo "# rule: STAGE6_GEMINI.md section 3; imp1's stop checkpoint merged on its start unless 98h_imp1d / 98i did not end"
  echo "# by their rules, T1pub (b) < 0, a think-budget rate > .15, or T4 < -2 se; then merged_rs1k3g26, variant B."
  echo "$NOTE"
  echo "START_NAME=$NAME"
  echo "START_MODEL=$MODEL"
  echo "START_RULE=$RULE"
  echo "START_REASON='$REASON'"
  echo "VARIANT=$VAR"
  echo "SHIFTS='$SHIFTS'"
  echo "SHIFTS_NOT_APPLIED='$NOTAPP'"
  echo "# for stage 98k: the tables pair pkb1 with its actual start's stored held-out episodes"
  echo "REF_NAME=$NAME"
  echo "$R1"; echo "$R4"; echo "$R3"; echo "$R2"; echo "T2PUB_REF_NAME=$T2NAME"
} > $ST.tmp && bash -n $ST.tmp && mv $ST.tmp $ST || { log "ABORT: $ST not written"; exit 5; }
log "start = $NAME ($MODEL), $RULE, variant $VAR, shifts '${SHIFTS:-none}' (not applied: '${NOTAPP:-none}'): $REASON"
exit 0

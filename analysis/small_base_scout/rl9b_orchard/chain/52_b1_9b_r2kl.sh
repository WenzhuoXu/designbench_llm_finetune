#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): 9B RL run2kl (coordinator 12-07 07:30) = run2 RESUMED from its newest checkpoint
# (LoRA + Adam state + lr scheduler + sampler, veRL resume_mode auto) with a KL term to the SFT start added:
# use_kl_loss true, kl_loss_coef 0.001, low_var_kl; reference = merged_run3 with the RL adapter disabled (no reference
# model is built under LoRA). Everything else is run2's (one optimizer step per update, lr 1e-5, estimator c).
# Code = $R9/impl_r2kl: a copy of impl_r2 whose only change is configs/b1_9b.yaml (local overlay/configs/b1_9b_r2kl.yaml).
# Run dir = $R9/run2kl, seeded on the first start from $R9/run2 (run2 stays the record of its own updates):
#   ckpt_gpg/global_step_N (N = run2's latest_checkpointed_iteration.txt) + latest_checkpointed_iteration.txt,
#   adv_scale.json, trigger.json, fallback/, rollout_cache/gpg_step<N+1>.pt if run2 had already cached that update's
#   rollout (then update N+1 reuses it: no generation), progress.jsonl lines with step <= N, and ckpt_backed.list = N
#   (step N is already on Drive in run2's folder). Seeding needs $R9/run2/DONE, i.e. stage 51 stopped first
#   (touch $R9/run2/STOP_REQUEST), so two trainers never write the same state.
# The stage script is impl_r2kl's copy of scripts/b1_stage_9b.sh (md5 78b6d004, unchanged): CHAIN_DIR/USR1 -> rc 75
# (resumes from run2kl's last checkpoint), progress rule / $R9/run2kl/STOP_REQUEST -> DONE + rc 0, refuses any path
# inside $W/dopt_b1 (rc 9), backs every new checkpoint up to gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2kl.
# Exit codes: those of b1_stage_9b.sh (0 finished, 5 pool / merged weights / impl_r2kl missing, 7 trainer failed,
# 9 a path inside dopt_b1, 75 time limit), 2 SWITCH.env missing, 4 run2 not stopped / seeding failed.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CONF=$R9/SWITCH.env
IMPL=$R9/impl_r2kl
SRC=$R9/run2
RUN=$R9/run2kl
VPY=$W/envs/verl/bin/python
log() { echo "$(date '+%F %T') [52_b1_9b_r2kl] $*"; }
[ -s $CONF ] || { log "ABORT: $CONF missing (template dopt_sft/pending/SWITCH.env.template)"; exit 2; }
source $CONF
: "${MODEL:?SWITCH.env: MODEL unset}"
for p in "$IMPL" "$SRC" "$RUN" "$MODEL"; do
  case "$(realpath -m "$p")/" in
    $W/dopt_b1/*) log "ABORT: $p is inside the 27B run's $W/dopt_b1"; exit 9 ;;
  esac
done
[ -s $MODEL/MERGE.json ] || { log "ABORT: merged start weights $MODEL/MERGE.json missing"; exit 5; }
[ -s $IMPL/configs/b1_9b.yaml ] && [ -s $IMPL/scripts/b1_stage_9b.sh ] \
  && grep -q '^    use_kl_loss: true' $IMPL/configs/b1_9b.yaml \
  || { log "ABORT: $IMPL lacks scripts/b1_stage_9b.sh or a configs/b1_9b.yaml with use_kl_loss true"; exit 5; }
rclone lsf gdrive:dopt_backup/trace/scratch/dopt/b1/pool_v1_9b/pool.jsonl --contimeout 30s --timeout 120s >/dev/null 2>&1 \
  || [ -s $R9/pool_v1_9b/pool.jsonl ] \
  || { log "ABORT: pool_v1_9b is neither on Drive (trace/scratch/dopt/b1/pool_v1_9b) nor in $R9/pool_v1_9b"; exit 5; }

# First start only: seed run2kl from run2's newest checkpoint. Later starts (USR1 / rc 75) resume run2kl's own checkpoints.
if [ ! -f $RUN/ckpt_gpg/latest_checkpointed_iteration.txt ]; then
  [ -e $RUN ] && { log "ABORT: $RUN exists without ckpt_gpg/latest_checkpointed_iteration.txt; move it aside first"; exit 4; }
  [ -f $SRC/DONE ] || { log "ABORT: $SRC/DONE missing: stop stage 51 first (touch $SRC/STOP_REQUEST)"; exit 4; }
  N=$(tr -d '[:space:]' < $SRC/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
  case "$N" in ''|*[!0-9]*) log "ABORT: no checkpoint step in $SRC/ckpt_gpg/latest_checkpointed_iteration.txt"; exit 4 ;; esac
  CK=$SRC/ckpt_gpg/global_step_$N
  ls $CK/actor/model_world_size_4_rank_*.pt $CK/actor/optim_world_size_4_rank_*.pt $CK/data.pt >/dev/null 2>&1 \
    || { log "ABORT: $CK lacks actor model / optim shards or data.pt"; exit 4; }
  T=$RUN.seed.$$
  rm -rf $T && mkdir -p $T/ckpt_gpg $T/logs || { log "ABORT: cannot create $T"; exit 4; }
  log "seeding $RUN from $CK"
  cp -a $CK $T/ckpt_gpg/ && diff -rq $CK $T/ckpt_gpg/global_step_$N >/dev/null \
    || { log "ABORT: copy of $CK into $T does not match byte for byte"; rm -rf $T; exit 4; }
  echo "$N" > $T/ckpt_gpg/latest_checkpointed_iteration.txt
  cp -a $SRC/adv_scale.json $SRC/trigger.json $T/ || { log "ABORT: adv_scale.json / trigger.json missing in $SRC"; rm -rf $T; exit 4; }
  [ -d $SRC/fallback ] && cp -a $SRC/fallback $T/
  NEXT=$((N + 1))
  if [ -s $SRC/rollout_cache/gpg_step$NEXT.pt ]; then
    mkdir -p $T/rollout_cache && cp -a $SRC/rollout_cache/gpg_step$NEXT.pt $T/rollout_cache/ \
      && log "update $NEXT's rollout (made by step $N's weights) is cached: run2kl reuses it" \
      || { log "ABORT: could not copy $SRC/rollout_cache/gpg_step$NEXT.pt"; rm -rf $T; exit 4; }
  fi
  $VPY - "$SRC/progress.jsonl" "$T/progress.jsonl" "$N" <<'PY' || { log "ABORT: progress.jsonl copy failed"; rm -rf $T; exit 4; }
import json, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
kept = []
for line in open(src, encoding="utf-8"):
    line = line.strip()
    if line and int(json.loads(line).get("step", 0)) <= n:
        kept.append(line)
with open(dst, "w", encoding="utf-8") as f:
    f.write("".join(l + "\n" for l in kept))
print(len(kept))
PY
  echo "$N" > $T/ckpt_backed.list
  printf '{"seeded_from": "%s", "step": %s, "time": "%s"}\n' "$CK" "$N" "$(date '+%FT%T')" > $T/SEEDED_FROM.json
  mv $T $RUN || { log "ABORT: mv $T $RUN failed"; exit 4; }
  log "seeded: $RUN resumes at update $NEXT from run2 step $N (adv_scale steps $($VPY -c "import json; s=json.load(open('$RUN/adv_scale.json'))['steps']; print(s[-1] if s else '-')"))"
fi
log "start: run $RUN, impl $IMPL, DOPT_B1_9B_MODEL=$MODEL, resume from step $(cat $RUN/ckpt_gpg/latest_checkpointed_iteration.txt)"
export DOPT_B1_9B_MODEL=$MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN POOL_WAIT_MIN=0
exec bash $IMPL/scripts/b1_stage_9b.sh

#!/bin/bash
# run2k seed (coordinator 12-07 23:04): run2's state as of global_step_24 in a new run dir, run2's files untouched.
#   ckpt_gpg/global_step_24   from run2's Drive backup (all 20 files: LoRA + optimizer + extra_state (lr scheduler, RNG)
#                             per rank, fsdp_config, lora_train_meta, huggingface/, data.pt = sampler + learner pool);
#                             rclone check against Drive; the 6 actor files against the md5s of the Orchard originals
#                             (rl9beval_expected/ckpt_g24.md5, the step-24 measurement's); data.pt against run2's own
#                             global_step_24/data.pt, still on disk (veRL rotation removes only actor/)
#   latest_checkpointed_iteration.txt = 24 (veRL resume_mode auto loads global_step_24 and continues at update 25)
#   adv_scale.json            run2's S after update 24, replayed (replay_adv_scale.py; two checks there)
#   trigger.json, fallback/   run2's (trigger decided at update 1: gpg; fallback = update 1's branch rows)
#   progress.jsonl            run2's lines with step <= 24
#   ckpt_backed.list = 24     (step 24 is on Drive in run2's folder)
#   SEEDED_FROM.json, SEED.md5 (checked by stage 57 before its first start)
# Writes $RUN only (built in $RUN.seed.<pid>, then mv), and puts the small seed files on Drive
# (orchard/project/dopt_b1_9b/run2k/seed). Exit 4 on any failed check.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; SRC=$R9/run2; RUN=$R9/run2k; N=${N:-24}
IMPL=$R9/impl_r2; VPY=$W/envs/verl/bin/python; P=$R9/r2k_prep
DCK=gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2/ckpt_gpg/global_step_$N
EXP=$R9/rl9beval_expected/ckpt_g$N.md5
log() { echo "$(date '+%F %T') [run2k seed] $*"; }
die() { log "ABORT: $*"; [ -n "${T:-}" ] && rm -rf "$T"; exit 4; }
[ -e $RUN ] && { log "ABORT: $RUN exists"; exit 4; }
T=$RUN.seed.$$; mkdir -p $T/ckpt_gpg $T/logs || die "cannot create $T"
log "fetching $DCK"
rclone copy $DCK $T/ckpt_gpg/global_step_$N --transfers 8 --contimeout 30s --timeout 300s --retries 5 \
  > $T/logs/seed_fetch.log 2>&1 || die "fetch of $DCK failed"
rclone check $DCK $T/ckpt_gpg/global_step_$N --contimeout 30s --timeout 300s >> $T/logs/seed_fetch.log 2>&1 \
  || die "global_step_$N differs from its Drive copy"
log "fetched: $(find $T/ckpt_gpg/global_step_$N -type f | wc -l) files, $(du -sh $T/ckpt_gpg/global_step_$N | cut -f1); rclone check = Drive"
(cd $T/ckpt_gpg/global_step_$N/actor && md5sum -c --quiet $EXP) >> $T/logs/seed_fetch.log 2>&1 \
  || die "actor files differ from the Orchard originals' md5s ($EXP)"
log "6 actor files = Orchard originals ($EXP)"
cmp -s $T/ckpt_gpg/global_step_$N/data.pt $SRC/ckpt_gpg/global_step_$N/data.pt || die "data.pt differs from run2's on-disk copy"
log "data.pt = run2/ckpt_gpg/global_step_$N/data.pt"
$VPY -I - $T/ckpt_gpg/global_step_$N/data.pt <<'PY' || die "data.pt unreadable"
import sys, torch
d = torch.load(sys.argv[1], weights_only=False)
def find(o, depth=0):
    if isinstance(o, dict):
        if "learner" in o and isinstance(o["learner"], list):
            return o
        for v in o.values():
            r = find(v, depth + 1) if depth < 6 else None
            if r is not None:
                return r
    return None
s = find(d)
print("data.pt keys:", list(d)[:12], "| learner entries:", len(s["learner"]) if s else "n/a",
      "| sampler update:", s.get("update") if s else "n/a")
PY
echo "$N" > $T/ckpt_gpg/latest_checkpointed_iteration.txt
$VPY -I $P/replay_adv_scale.py $SRC/logs/train_gpg.log $IMPL/configs/adv_scale_seed_9b_u1.json $SRC/adv_scale.json \
  $T/adv_scale.json $N $IMPL || die "adv_scale replay failed"
cp -a $SRC/trigger.json $T/ && cp -a $SRC/fallback $T/ || die "trigger.json / fallback copy failed"
$VPY -I - "$SRC/progress.jsonl" "$T/progress.jsonl" "$N" <<'PY' || die "progress.jsonl copy failed"
import json, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
kept = [l.strip() for l in open(src, encoding="utf-8") if l.strip() and int(json.loads(l).get("step", 0)) <= n]
open(dst, "w", encoding="utf-8").write("".join(l + "\n" for l in kept))
print("progress.jsonl lines kept:", len(kept), "last step:", json.loads(kept[-1]).get("step") if kept else None)
PY
echo "$N" > $T/ckpt_backed.list
printf '{"seeded_from": "%s", "drive_copy": "%s", "step": %s, "adv_scale": "replayed (replay_adv_scale.py)", "time": "%s"}\n' \
  "$SRC/ckpt_gpg/global_step_$N" "$DCK" "$N" "$(date '+%FT%T')" > $T/SEEDED_FROM.json
(cd $T && find ckpt_gpg adv_scale.json trigger.json fallback progress.jsonl ckpt_backed.list SEEDED_FROM.json -type f \
  | sort | xargs md5sum) > $T/SEED.md5 || die "SEED.md5"
mv $T $RUN || die "mv $T $RUN failed"
T=
log "seeded: $RUN (update 25 next); SEED.md5 $(md5sum < $RUN/SEED.md5 | cut -c1-8), $(wc -l < $RUN/SEED.md5) files"
mkdir -p $RUN/logs
for f in adv_scale.json trigger.json progress.jsonl SEEDED_FROM.json SEED.md5 ckpt_backed.list; do
  ~/bin/gbk.sh $RUN/$f orchard/project/dopt_b1_9b/run2k/seed/$f keep 2>/dev/null | grep -q 'check=ok' \
    || log "Drive copy of $f did not pass the check"
done
log "seed files on Drive: orchard/project/dopt_b1_9b/run2k/seed"

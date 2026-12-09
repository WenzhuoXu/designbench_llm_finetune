#!/bin/bash
# cap2 seed (coordinator 12-08 21:35): cap1's state as of global_step_20 in a new run dir; cap1's files are only read.
# Called by stages/61_cap2_9b.sh at its first start (cap2 not yet seeded); the run2k convention (r2k_prep/
# build_run2k_seed.sh), with the checkpoint copied from cap1's own disk instead of Drive (cap1 has just ended):
#   ckpt_gpg/global_step_20   cap1/ckpt_gpg/global_step_20, every file (LoRA + optimizer + extra_state (lr scheduler, RNG)
#                             per rank, fsdp_config, lora_train_meta, huggingface/, data.pt = sampler + learner pool),
#                             md5 of every copied file = cap1's original
#   latest_checkpointed_iteration.txt = 20 (veRL resume_mode auto loads global_step_20 and continues at update 21)
#   adv_scale.json            cap1's, after update 20 (its "steps" must end at 20); the cap2 re-seed happens in training
#   trigger.json, fallback/   cap1's (trigger decided at update 1: gpg)
#   progress.jsonl            cap1's lines with step <= 20 (cap2 writes mode gpg_advh; the stop rule counts it apart)
#   ckpt_backed.list = 20     (step 20 is on Drive in cap1's folder)
#   SEEDED_FROM.json, SEED.md5
# Refuses (exit 4, nothing written) unless cap1/DONE exists, cap1's latest checkpoint is 20 and global_step_20 holds
# actor/ and data.pt. Writes $RUN only (built in $RUN.seed.<pid>, then mv) and puts the small seed files on Drive
# (orchard/project/dopt_b1_9b/cap2/seed).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; SRC=$R9/cap1; RUN=${RUN:-$R9/cap2}; N=20
VPY=$W/envs/verl/bin/python
log() { echo "$(date '+%F %T') [cap2 seed] $*"; }
die() { log "ABORT: $*"; [ -n "${T:-}" ] && rm -rf "$T"; exit 4; }
[ -e $RUN ] && { log "ABORT: $RUN exists"; exit 4; }
[ -f $SRC/DONE ] || die "cap1 has not finished ($SRC/DONE missing)"
L=$(cat $SRC/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
[ "$L" = "$N" ] || die "cap1's latest checkpoint is '$L', not $N"
G=$SRC/ckpt_gpg/global_step_$N
[ -d $G/actor ] && [ -s $G/data.pt ] || die "$G lacks actor/ or data.pt"
$VPY -I -c "
import json, sys
st = json.load(open('$SRC/adv_scale.json'))
s = [int(x) for x in st.get('steps', [])]
assert s and max(s) == $N and $N in s, ('adv_scale steps', s[-5:])
print('cap1 adv_scale: steps', len(s), 'last', max(s), 'S', {k: round(float(v), 4) for k, v in sorted(st['S'].items())})
" || die "cap1's adv_scale.json does not end at step $N"
[ "$($VPY -I -c "import json; print(json.load(open('$SRC/trigger.json')).get('mode'))" 2>/dev/null)" = gpg ] \
  || die "cap1's trigger.json is missing or not mode gpg"
T=$RUN.seed.$$; mkdir -p $T/ckpt_gpg $T/logs || die "cannot create $T"
(cd $G && find . -type f | sort | xargs md5sum) > $T/logs/cap1_step$N.md5 || die "md5 of $G failed"
cp -a $G $T/ckpt_gpg/ || die "copy of $G failed"
(cd $T/ckpt_gpg/global_step_$N && md5sum -c --quiet $T/logs/cap1_step$N.md5) > $T/logs/seed_check.log 2>&1 \
  || die "the copy of global_step_$N differs from cap1's ($T/logs/seed_check.log)"
log "global_step_$N copied: $(wc -l < $T/logs/cap1_step$N.md5) files, $(du -sh $T/ckpt_gpg/global_step_$N | cut -f1), md5 = cap1's"
echo "$N" > $T/ckpt_gpg/latest_checkpointed_iteration.txt
cp -a $SRC/adv_scale.json $SRC/trigger.json $T/ || die "adv_scale.json / trigger.json copy failed"
[ -d $SRC/fallback ] && { cp -a $SRC/fallback $T/ || die "fallback copy failed"; }
$VPY -I - "$SRC/progress.jsonl" "$T/progress.jsonl" "$N" <<'PY' || die "progress.jsonl copy failed"
import json, os, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
kept = []
if os.path.exists(src):
    for l in open(src, encoding="utf-8"):
        if l.strip():
            try:
                if int(json.loads(l).get("step", 0)) <= n:
                    kept.append(l.strip())
            except ValueError:
                pass
open(dst, "w", encoding="utf-8").write("".join(l + "\n" for l in kept))
print("progress.jsonl lines kept:", len(kept))
PY
echo "$N" > $T/ckpt_backed.list
MJ=$(grep -h "start = merged SFT" $SRC/LOG.txt 2>/dev/null | tail -1 | sed 's/.*start = merged SFT //' | tr -d '"\\' | cut -c1-120)
printf '{"seeded_from": "%s", "drive_copy": "gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap1/ckpt_gpg/global_step_%s", "step": %s, "cap1_start": "%s", "adv_scale": "cap1 after update %s", "time": "%s"}\n' \
  "$G" "$N" "$N" "$MJ" "$N" "$(date '+%FT%T')" > $T/SEEDED_FROM.json
(cd $T && find ckpt_gpg adv_scale.json trigger.json progress.jsonl ckpt_backed.list SEEDED_FROM.json -type f \
  | sort | xargs md5sum; if [ -d fallback ]; then find fallback -type f | sort | xargs md5sum; fi) > $T/SEED.md5 \
  || die "SEED.md5"
mv $T $RUN || die "mv $T $RUN failed"
T=
log "seeded: $RUN (update 21 next); SEED.md5 $(md5sum < $RUN/SEED.md5 | cut -c1-8), $(wc -l < $RUN/SEED.md5) files"
for f in adv_scale.json trigger.json progress.jsonl SEEDED_FROM.json SEED.md5 ckpt_backed.list; do
  ~/bin/gbk.sh $RUN/$f orchard/project/dopt_b1_9b/cap2/seed/$f keep 2>/dev/null | grep -q 'check=ok' \
    || log "Drive copy of $f did not pass the check"
done
log "seed files on Drive: orchard/project/dopt_b1_9b/cap2/seed"
exit 0

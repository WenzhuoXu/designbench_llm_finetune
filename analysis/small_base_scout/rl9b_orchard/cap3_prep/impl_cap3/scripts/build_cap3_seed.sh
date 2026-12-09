#!/bin/bash
# cap3 seed (coordinator 12-09 08:20): cap2's state as of global_step_44 in a new run dir; cap2's files are only read.
# Called by stages/62_cap3_9b.sh at its first start (cap3 not yet seeded); impl_cap2's build_cap2_seed.sh with cap2 -> cap3:
#   ckpt_gpg/global_step_44   cap2/ckpt_gpg/global_step_44, every file (LoRA + optimizer + extra_state (lr scheduler, RNG)
#                             per rank, fsdp_config, lora_train_meta, huggingface/, data.pt = sampler + learner pool),
#                             md5 of every copied file = cap2's original
#   latest_checkpointed_iteration.txt = 44 (veRL resume_mode auto loads global_step_44 and continues at update 45)
#   adv_scale.json            cap2's, after update 44 (its "steps" must end at 44), with ONE change: T4|improve is taken out
#                             of "reseeded" and of "reseed_buf", because trainer.py re-seeds only cells not listed in
#                             "reseeded" and T4|improve's carried S is in linear units (cap3 pays T4 improve in log units);
#                             T4|improve's cap2 record (S carried, "reseeded" step, "reseed_from") is kept under
#                             "cap2_T4_improve". Every other value is cap2's.
#   trigger.json, fallback/   cap2's
#   progress.jsonl            cap2's lines with step <= 44 (cap3 writes the same tag gpg_mix1_advh; with W 24 the rule needs 72
#                             batches of the tag, cap1's lines are tagged advc, so cap2 + cap3 = 48 cannot reach it)
#   ckpt_backed.list = 44     (step 44 is on Drive in cap2's folder)
#   SEEDED_FROM.json, SEED.md5
# Refuses (exit 4, nothing written) unless cap2/DONE exists, cap2's latest checkpoint is 44 and global_step_44 holds
# actor/ and data.pt. Writes $RUN only (built in $RUN.seed.<pid>, then mv) and puts the small seed files on Drive
# (orchard/project/dopt_b1_9b/cap3/seed).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; SRC=$R9/cap2; RUN=${RUN:-$R9/cap3}; N=44
VPY=$W/envs/verl/bin/python
log() { echo "$(date '+%F %T') [cap3 seed] $*"; }
die() { log "ABORT: $*"; [ -n "${T:-}" ] && rm -rf "$T"; exit 4; }
[ -e $RUN ] && { log "ABORT: $RUN exists"; exit 4; }
[ -f $SRC/DONE ] || die "cap2 has not finished ($SRC/DONE missing)"
L=$(cat $SRC/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
[ "$L" = "$N" ] || die "cap2's latest checkpoint is '$L', not $N"
G=$SRC/ckpt_gpg/global_step_$N
[ -d $G/actor ] && [ -s $G/data.pt ] || die "$G lacks actor/ or data.pt"
$VPY -I -c "
import json, sys
st = json.load(open('$SRC/adv_scale.json'))
s = [int(x) for x in st.get('steps', [])]
assert s and max(s) == $N and $N in s, ('adv_scale steps', s[-5:])
print('cap2 adv_scale: steps', len(s), 'last', max(s), 'S', {k: round(float(v), 4) for k, v in sorted(st['S'].items())},
      'reseeded', st.get('reseeded'))
" || die "cap2's adv_scale.json does not end at step $N"
[ "$($VPY -I -c "import json; print(json.load(open('$SRC/trigger.json')).get('mode'))" 2>/dev/null)" = gpg ] \
  || die "cap2's trigger.json is missing or not mode gpg"
T=$RUN.seed.$$; mkdir -p $T/ckpt_gpg $T/logs || die "cannot create $T"
(cd $G && find . -type f | sort | xargs md5sum) > $T/logs/cap2_step$N.md5 || die "md5 of $G failed"
cp -a $G $T/ckpt_gpg/ || die "copy of $G failed"
(cd $T/ckpt_gpg/global_step_$N && md5sum -c --quiet $T/logs/cap2_step$N.md5) > $T/logs/seed_check.log 2>&1 \
  || die "the copy of global_step_$N differs from cap2's ($T/logs/seed_check.log)"
log "global_step_$N copied: $(wc -l < $T/logs/cap2_step$N.md5) files, $(du -sh $T/ckpt_gpg/global_step_$N | cut -f1), md5 = cap2's"
echo "$N" > $T/ckpt_gpg/latest_checkpointed_iteration.txt
cp -a $SRC/trigger.json $T/ || die "trigger.json copy failed"
$VPY -I - "$SRC/adv_scale.json" "$T/adv_scale.json" <<'PY' || die "adv_scale.json re-seed edit failed"
import json, sys
src, dst = sys.argv[1], sys.argv[2]
st = json.load(open(src))
c = "T4|improve"
rec = {"S": st["S"].get(c), "reseeded": (st.get("reseeded") or {}).get(c),
       "reseed_from": (st.get("reseed_from") or {}).get(c), "reseed_buf": (st.get("reseed_buf") or {}).get(c)}
(st.get("reseeded") or {}).pop(c, None)
(st.get("reseed_buf") or {}).pop(c, None)
st["cap2_T4_improve"] = rec
json.dump(st, open(dst, "w"), indent=1)
print("adv_scale: T4|improve out of reseeded / reseed_buf; cap2 record", rec, "reseeded now", st.get("reseeded"))
PY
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
C1=$($VPY -I -c "import json; print(json.load(open('$SRC/SEEDED_FROM.json')).get('cap1_start', ''))" 2>/dev/null)
printf '{"seeded_from": "%s", "drive_copy": "gdrive:dopt_backup/orchard/project/dopt_b1_9b/cap2/ckpt_gpg/global_step_%s", "step": %s, "cap1_start": "%s", "adv_scale": "cap2 after update %s, T4|improve out of reseeded", "time": "%s"}\n' \
  "$G" "$N" "$N" "$C1" "$N" "$(date '+%FT%T')" > $T/SEEDED_FROM.json
(cd $T && find ckpt_gpg adv_scale.json trigger.json progress.jsonl ckpt_backed.list SEEDED_FROM.json -type f \
  | sort | xargs md5sum; if [ -d fallback ]; then find fallback -type f | sort | xargs md5sum; fi) > $T/SEED.md5 \
  || die "SEED.md5"
mv $T $RUN || die "mv $T $RUN failed"
T=
log "seeded: $RUN (update 45 next); SEED.md5 $(md5sum < $RUN/SEED.md5 | cut -c1-8), $(wc -l < $RUN/SEED.md5) files"
for f in adv_scale.json trigger.json progress.jsonl SEEDED_FROM.json SEED.md5 ckpt_backed.list; do
  ~/bin/gbk.sh $RUN/$f orchard/project/dopt_b1_9b/cap3/seed/$f keep 2>/dev/null | grep -q 'check=ok' \
    || log "Drive copy of $f did not pass the check"
done
log "seed files on Drive: orchard/project/dopt_b1_9b/cap3/seed"
exit 0

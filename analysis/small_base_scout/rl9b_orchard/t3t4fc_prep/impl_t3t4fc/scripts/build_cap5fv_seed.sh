#!/bin/bash
# cap5fv seed (stage 66; coordinator 12-11 phase 1 item 5; attack A10): a NEW run dir for a fresh LoRA on the merged start model.
#   trigger.json        {"mode": "gpg"} (GPG continues after update 1; no pair fallback)
#   vf/archive0/        ext_v4's per-problem design archive: arch_T1..T4.pkl + extract_report.json (sha1-checked ext_v4)
#   SEEDED_FROM.json    the start pair (coordinator 12-11 phase 2 item 6: merged start dir + its MERGE.json sha1, the stored
#                       baseline episodes of that start = runs/<arm> of its three-seed held-out measurement), ext_v4, time.
#                       Stage 66 and the stage-67 tables read the pair from here; it is fixed before update 1.
#   SEED.md5            md5 of every file above
# No checkpoint (veRL starts at update 1 with a fresh LoRA, B = 0), no progress.jsonl, no adv_scale.json (update 1 self-seeds;
# 66_cap5fv_9b.sh exports DOPT_B1_ADV_SEED=none so b1_stage_9b.sh does not write one). The start model and ext_v4 are only read.
#   RUN          run dir to create (default $R9/cap5fv); refuses if it exists
#   START_MODEL  merged start directory (must hold MERGE.json)
#   BASELINE_EPISODES  the start's stored three-seed held-out episodes (runs/<arm> with episodes_T1..T4/<method>/*__s{0,1,2}.jsonl)
#   VF_EXT       ext_v4 directory (default $R9/vm_data/ext_v4)
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b
RUN=${RUN:-$R9/cap5fv}; START_MODEL=${START_MODEL:?START_MODEL unset}; EXT=${VF_EXT:-$R9/vm_data/ext_v4}
BASE_EP=${BASELINE_EPISODES:?BASELINE_EPISODES unset}
log() { echo "$(date '+%F %T') [cap5fv seed] $*"; }
die() { log "ABORT: $*"; [ -n "${T:-}" ] && rm -rf "$T"; exit 4; }
[ -e $RUN ] && { log "ABORT: $RUN exists"; exit 4; }
for p in "$RUN" "$START_MODEL" "$EXT" "$BASE_EP"; do
  case "$(realpath -m "$p")/" in $W/dopt_b1/*) die "$p is inside the 27B run's $W/dopt_b1" ;; esac
done
[ -s $START_MODEL/MERGE.json ] || die "$START_MODEL/MERGE.json missing"
NB=$(ls $BASE_EP/episodes_T4/*/*__s[012].jsonl 2>/dev/null | wc -l)
[ "$NB" -ge 30 ] || die "baseline episodes $BASE_EP: $NB T4 episodes of seeds 0-2 (expected 30)"
BMETH=$(basename "$(dirname "$(ls $BASE_EP/episodes_T4/*/*__s0.jsonl | head -1)")")
[ -s $EXT/extract_report.json ] && ls $EXT/arch_T1.pkl $EXT/arch_T2.pkl $EXT/arch_T3.pkl $EXT/arch_T4.pkl >/dev/null 2>&1 \
  || die "ext_v4 archive missing in $EXT"
T=$RUN.seed.$$; mkdir -p $T/logs $T/vf/archive0 || die "cannot create $T"
echo '{"mode": "gpg", "note": "cap5fv: fresh LoRA on the merged start; GPG from update 1 (no pair fallback)"}' > $T/trigger.json
cp -a $EXT/arch_T?.pkl $EXT/extract_report.json $T/vf/archive0/ || die "archive copy failed"
(cd $EXT && md5sum arch_T?.pkl extract_report.json) > $T/logs/ext_v4.md5 && (cd $T/vf/archive0 && md5sum -c --quiet $T/logs/ext_v4.md5) \
  || die "archive copy differs from ext_v4"
MSHA=$(sha1sum < $START_MODEL/MERGE.json | cut -c1-40)
printf '{"seeded_from": "fresh LoRA", "start_model": "%s", "start_model_merge_sha1": "%s", "baseline_episodes": "%s", "baseline_method": "%s", "baseline_T4_episodes": %s, "archive0": "ext_v4 (%s)", "adv_scale": "absent (update 1 self-seeds)", "checkpoint": "none", "time": "%s"}\n' \
  "$START_MODEL" "$MSHA" "$BASE_EP" "$BMETH" "$NB" "$EXT" "$(date '+%FT%T')" > $T/SEEDED_FROM.json
(cd $T && find trigger.json SEEDED_FROM.json vf/archive0 -type f | sort | xargs md5sum) > $T/SEED.md5 || die "SEED.md5"
mv $T $RUN || die "mv $T $RUN failed"
T=
log "seeded: $RUN (fresh LoRA on $START_MODEL, MERGE.json sha1 ${MSHA:0:12}); SEED.md5 $(wc -l < $RUN/SEED.md5) files"
[ -n "${SEED_NO_DRIVE:-}" ] && { log "SEED_NO_DRIVE set: no Drive copy"; exit 0; }
for f in trigger.json SEEDED_FROM.json SEED.md5; do
  ~/bin/gbk.sh $RUN/$f orchard/project/dopt_b1_9b/$(basename $RUN)/seed/$f keep 2>/dev/null | grep -q 'check=ok' \
    || log "Drive copy of $f did not pass the check"
done
exit 0

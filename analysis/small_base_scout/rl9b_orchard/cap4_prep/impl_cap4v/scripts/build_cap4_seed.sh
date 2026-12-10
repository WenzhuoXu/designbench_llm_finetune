#!/bin/bash
# cap4 seed (coordinator 12-09; analysis/b27_eval_20261207/PLAN_cap4_20261209.md START): the start run's state at its start step
# in a new run dir; the start run's files are only read. Called by stages/64_cap4_9b.sh (first start, or after a start switch).
#   SRC_RUN    the start run dir (default $R9/cap3)
#   SRC_STEP   "final" (default): the start run must have DONE and its latest checkpoint is taken; or a step number N whose
#              global_step_N exists and is the run's last adv_scale step
#   BRANCH     nr | rec (recorded in SEEDED_FROM.json); START_SHA1 = sha1 of the start file the stage read (recorded)
# Copies (build_cap3_seed.sh's rules with the start as a parameter):
#   ckpt_gpg/global_step_N   every file (LoRA + optimizer + extra_state (lr scheduler, RNG) per rank, fsdp_config, lora_train_meta,
#                            huggingface/, data.pt = sampler + learner pool), md5 of every copied file = the original
#   latest_checkpointed_iteration.txt = N (veRL resume_mode auto continues at update N + 1)
#   adv_scale.json           the start run's (its "steps" must end at N), with the four improve cells taken out of "reseeded" and
#                            "reseed_buf" (each re-seeds once from its own j = 0 range in cap4's units; their earlier records kept
#                            under "pre_cap4_<cell>"); every other value is the start run's
#   trigger.json, fallback/  the start run's
#   progress.jsonl           the start run's lines with step <= N (cap4 writes tag gpg_cap4; the rule reads only that tag)
#   ckpt_backed.list = N, SEEDED_FROM.json, SEED.md5
# Refuses (exit 4, nothing written) on any failed condition. Writes $RUN only (built in $RUN.seed.<pid>, then mv) and puts the
# small seed files on Drive (orchard/project/dopt_b1_9b/cap4/seed).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b
SRC=${SRC_RUN:-$R9/cap3}; STEP=${SRC_STEP:-final}; RUN=${RUN:-$R9/cap4}; BR=${BRANCH:?BRANCH unset}; SSHA=${START_SHA1:-}
VPY=$W/envs/verl/bin/python
CELLS='["T1|improve", "T2|improve", "T3|improve", "T4|improve"]'
log() { echo "$(date '+%F %T') [cap4 seed] $*"; }
die() { log "ABORT: $*"; [ -n "${T:-}" ] && rm -rf "$T"; exit 4; }
[ -e $RUN ] && { log "ABORT: $RUN exists"; exit 4; }
case "$(realpath -m "$SRC")/" in $W/dopt_b1/*) die "start run $SRC is inside the 27B run's $W/dopt_b1" ;; esac
L=$(cat $SRC/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
if [ "$STEP" = final ]; then
  [ -f $SRC/DONE ] || die "start run $SRC has not finished ($SRC/DONE missing); SRC_STEP=final needs its final checkpoint"
  N=$L
else
  N=$STEP
fi
[[ "$N" =~ ^[0-9]+$ ]] || die "start step '$N' is not a number (latest '$L')"
G=$SRC/ckpt_gpg/global_step_$N
[ -d $G/actor ] && [ -s $G/data.pt ] || die "$G lacks actor/ or data.pt"
$VPY -I -c "
import json
st = json.load(open('$SRC/adv_scale.json'))
s = [int(x) for x in st.get('steps', [])]
assert s and max(s) == $N, ('adv_scale steps end at', max(s) if s else None, 'not', $N)
print('start adv_scale: steps', len(s), 'last', max(s), 'S', {k: round(float(v), 4) for k, v in sorted(st['S'].items())},
      'reseeded', st.get('reseeded'))
" || die "the start run's adv_scale.json does not end at step $N"
[ "$($VPY -I -c "import json; print(json.load(open('$SRC/trigger.json')).get('mode'))" 2>/dev/null)" = gpg ] \
  || die "the start run's trigger.json is missing or not mode gpg"
T=$RUN.seed.$$; mkdir -p $T/ckpt_gpg $T/logs || die "cannot create $T"
(cd $G && find . -type f | sort | xargs md5sum) > $T/logs/start_step$N.md5 || die "md5 of $G failed"
cp -a $G $T/ckpt_gpg/ || die "copy of $G failed"
(cd $T/ckpt_gpg/global_step_$N && md5sum -c --quiet $T/logs/start_step$N.md5) > $T/logs/seed_check.log 2>&1 \
  || die "the copy of global_step_$N differs from the start run's ($T/logs/seed_check.log)"
log "global_step_$N copied from $SRC: $(wc -l < $T/logs/start_step$N.md5) files, $(du -sh $T/ckpt_gpg/global_step_$N | cut -f1), md5 = original"
echo "$N" > $T/ckpt_gpg/latest_checkpointed_iteration.txt
cp -a $SRC/trigger.json $T/ || die "trigger.json copy failed"
$VPY -I - "$SRC/adv_scale.json" "$T/adv_scale.json" "$CELLS" <<'PY' || die "adv_scale.json re-seed edit failed"
import json, sys
src, dst, cells = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
st = json.load(open(src))
for c in cells:
    rec = {"S": st["S"].get(c), "reseeded": (st.get("reseeded") or {}).get(c),
           "reseed_from": (st.get("reseed_from") or {}).get(c), "reseed_buf": (st.get("reseed_buf") or {}).get(c)}
    (st.get("reseeded") or {}).pop(c, None)
    (st.get("reseed_buf") or {}).pop(c, None)
    (st.get("reseed_from") or {}).pop(c, None)
    st["pre_cap4_" + c] = rec
json.dump(st, open(dst, "w"), indent=1)
print("adv_scale: improve cells out of reseeded / reseed_buf / reseed_from; reseeded now", st.get("reseeded"),
      "S", {k: round(float(v), 4) for k, v in sorted(st["S"].items())})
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
printf '{"seeded_from": "%s", "start_run": "%s", "step": %s, "step_rule": "%s", "branch": "%s", "start_env_sha1": "%s", "cap1_start": "%s", "adv_scale": "start run after update %s, the four improve cells out of reseeded", "time": "%s"}\n' \
  "$G" "$SRC" "$N" "$STEP" "$BR" "$SSHA" "$C1" "$N" "$(date '+%FT%T')" > $T/SEEDED_FROM.json
(cd $T && find ckpt_gpg adv_scale.json trigger.json progress.jsonl ckpt_backed.list SEEDED_FROM.json -type f \
  | sort | xargs md5sum; if [ -d fallback ]; then find fallback -type f | sort | xargs md5sum; fi) > $T/SEED.md5 \
  || die "SEED.md5"
mv $T $RUN || die "mv $T $RUN failed"
T=
log "seeded: $RUN (update $((N + 1)) next, branch $BR); SEED.md5 $(md5sum < $RUN/SEED.md5 | cut -c1-8), $(wc -l < $RUN/SEED.md5) files"
for f in adv_scale.json trigger.json progress.jsonl SEEDED_FROM.json SEED.md5 ckpt_backed.list; do
  ~/bin/gbk.sh $RUN/$f orchard/project/dopt_b1_9b/cap4/seed/$f keep 2>/dev/null | grep -q 'check=ok' \
    || log "Drive copy of $f did not pass the check"
done
log "seed files on Drive: orchard/project/dopt_b1_9b/cap4/seed"
exit 0

#!/bin/bash
# cap4v seed (stage 64; coordinator 12-09 build order edit 4; roundtable 20261209-152850-77db P3 (C)): the start run's state at
# its final step in a new run dir, adv_scale.json ABSENT (update 1 self-seeds every active cell from its own j = 0 contrast
# rows, trainer.py _g_advantages), and the value model's per-problem design archive brought up to the start step. The start
# run's files are only read. Called by stages/64_cap4v_9b.sh (first start, or after a start switch).
#   SRC_RUN    the start run dir (default $R9/cap3)
#   SRC_STEP   "final" (default): the start run must have DONE and its latest checkpoint is taken; or a step number N whose
#              global_step_N exists and is the run's last adv_scale step (dry build: cap2 step 44)
#   START_SHA1 sha1 of the start file the stage read (recorded)
# Copies (build_cap4_seed.sh's rules without the adv_scale file):
#   ckpt_gpg/global_step_N   every file (LoRA + optimizer + extra_state (lr scheduler, RNG) per rank, fsdp_config, lora_train_meta,
#                            huggingface/, data.pt = sampler + learner pool), md5 of every copied file = the original
#   latest_checkpointed_iteration.txt = N (veRL resume_mode auto continues at update N + 1)
#   trigger.json, fallback/  the start run's
#   progress.jsonl           the start run's lines with step <= N (cap4v writes tag gpg_cap4v; the rule reads only that tag)
#   vf/archive0/             arch_T*.pkl = ext_v4's archive (vm_data/ext_v4) plus the designs of the start run's updates after
#                            the last one ext_v4 read (ext_v4 extract_report.json "checkpoints"[start run name]) up to N, by one
#                            extractor pass in refresh mode (dopt_vm/extract.py --rl-dir over links to those updates' session
#                            logs --archive ext_v4); update N + 1's rows are featurized against this archive
#   ckpt_backed.list = N, SEEDED_FROM.json, SEED.md5
# Refuses (exit 4, nothing written) on any failed condition. Writes $RUN only (built in $RUN.seed.<pid>, then mv) and puts the
# small seed files on Drive (orchard/project/dopt_b1_9b/<run name>/seed).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b
SRC=${SRC_RUN:-$R9/cap3}; STEP=${SRC_STEP:-final}; RUN=${RUN:-$R9/cap4v}; SSHA=${START_SHA1:-}
IMPL=${DOPT_B1_9B_IMPL:-$R9/impl_cap4v}; EXT=${VF_EXT:-$R9/vm_data/ext_v4}
VPY=$W/envs/verl/bin/python
log() { echo "$(date '+%F %T') [cap4v seed] $*"; }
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
print('start adv_scale (not copied): steps', len(s), 'last', max(s))
" || die "the start run's adv_scale.json does not end at step $N"
[ "$($VPY -I -c "import json; print(json.load(open('$SRC/trigger.json')).get('mode'))" 2>/dev/null)" = gpg ] \
  || die "the start run's trigger.json is missing or not mode gpg"
[ -s $EXT/extract_report.json ] && ls $EXT/arch_T1.pkl $EXT/arch_T2.pkl $EXT/arch_T3.pkl $EXT/arch_T4.pkl >/dev/null 2>&1 \
  || die "ext_v4 archive missing in $EXT"
T=$RUN.seed.$$; mkdir -p $T/ckpt_gpg $T/logs $T/vf || die "cannot create $T"
(cd $G && find . -type f | sort | xargs md5sum) > $T/logs/start_step$N.md5 || die "md5 of $G failed"
cp -a $G $T/ckpt_gpg/ || die "copy of $G failed"
(cd $T/ckpt_gpg/global_step_$N && md5sum -c --quiet $T/logs/start_step$N.md5) > $T/logs/seed_check.log 2>&1 \
  || die "the copy of global_step_$N differs from the start run's ($T/logs/seed_check.log)"
log "global_step_$N copied from $SRC: $(wc -l < $T/logs/start_step$N.md5) files, $(du -sh $T/ckpt_gpg/global_step_$N | cut -f1), md5 = original"
echo "$N" > $T/ckpt_gpg/latest_checkpointed_iteration.txt
cp -a $SRC/trigger.json $T/ || die "trigger.json copy failed"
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
# value-model archive up to the start step
SNAME=$(basename $SRC)
E0=$($VPY -I -c "import json, sys; print(json.load(open(sys.argv[1]))['checkpoints'].get(sys.argv[2], 0))" $EXT/extract_report.json $SNAME) \
  || die "ext_v4 extract_report.json unreadable"
LNK=$T/vf/seed_logs/step00000; mkdir -p $LNK
nl=0
for s in $(seq $((E0 + 1)) $N); do
  d=$SRC/rollouts_gpg/step$(printf %05d $s)
  [ -d $d ] || die "$d missing (start run update $s, after ext_v4's last update $E0)"
  for f in $d/*.jsonl; do ln -s $f $LNK/s$(printf %05d $s)_$(basename $f); nl=$((nl + 1)); done
done
if [ $nl -gt 0 ]; then
  log "archive: ext_v4 + $nl session logs of $SNAME updates $((E0 + 1))-$N"
  ( source $W/dopt/solvers/env.sh
    PYTHONPATH=$R9/harness:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 \
      $DOPT_PYTHON -m dopt_vm.extract --rl-dir $LNK --stage seed_$SNAME --archive $EXT --out $T/vf/archive0 \
      --workers ${VF_SEED_WORKERS:-32} ) > $T/logs/archive0_extract.log 2>&1 \
    || die "archive extension failed ($T/logs/archive0_extract.log)"
  [ -s $T/vf/archive0/extract_report.json ] || die "archive extension wrote no report"
  rm -f $T/vf/archive0/T?.npz                         # rows of the start run's updates are not used (archive only)
else
  log "archive: ext_v4's (it already holds $SNAME up to update $E0 >= $N)"
  mkdir -p $T/vf/archive0 && cp -a $EXT/arch_T?.pkl $EXT/extract_report.json $T/vf/archive0/ || die "archive copy failed"
fi
rm -rf $T/vf/seed_logs
echo "$N" > $T/ckpt_backed.list
C1=$($VPY -I -c "import json; print(json.load(open('$SRC/SEEDED_FROM.json')).get('cap1_start', ''))" 2>/dev/null)
printf '{"seeded_from": "%s", "start_run": "%s", "step": %s, "step_rule": "%s", "start_env_sha1": "%s", "cap1_start": "%s", "adv_scale": "absent (update %s self-seeds)", "archive0": "ext_v4 + %s logs of %s updates %s-%s", "time": "%s"}\n' \
  "$G" "$SRC" "$N" "$STEP" "$SSHA" "$C1" "$((N + 1))" "$nl" "$SNAME" "$((E0 + 1))" "$N" "$(date '+%FT%T')" > $T/SEEDED_FROM.json
(cd $T && find ckpt_gpg trigger.json progress.jsonl ckpt_backed.list SEEDED_FROM.json vf/archive0 -type f \
  | sort | xargs md5sum; if [ -d fallback ]; then find fallback -type f | sort | xargs md5sum; fi) > $T/SEED.md5 \
  || die "SEED.md5"
mv $T $RUN || die "mv $T $RUN failed"
T=
log "seeded: $RUN (update $((N + 1)) next, adv_scale.json absent); SEED.md5 $(md5sum < $RUN/SEED.md5 | cut -c1-8), $(wc -l < $RUN/SEED.md5) files"
[ -n "${SEED_NO_DRIVE:-}" ] && { log "SEED_NO_DRIVE set (dry build): no Drive copy"; exit 0; }
for f in trigger.json progress.jsonl SEEDED_FROM.json SEED.md5 ckpt_backed.list; do
  ~/bin/gbk.sh $RUN/$f orchard/project/dopt_b1_9b/$(basename $RUN)/seed/$f keep 2>/dev/null | grep -q 'check=ok' \
    || log "Drive copy of $f did not pass the check"
done
log "seed files on Drive: orchard/project/dopt_b1_9b/$(basename $RUN)/seed"
exit 0

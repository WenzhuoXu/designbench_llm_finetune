#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh), recovery 12-14: /project/community/wxu2 lost cache, chain_boundary_20261212, dopt,
# dopt_b1, dopt_b1_9b, dopt_sft between 11:29 and 11:37. This stage rebuilds what lab27 step 7 (stages 94 / 95) reads, on
# the chain job's node (file work only, no GPU), then installs stages 94 and 95:
#   1. Drive tarballs of 12-13 04:3x (wipe_20261213): lab27 tree without the run directories and r5; code tree without
#      the adapter copies and without dopt_sft's stages / logs (dopt_sft/code only).
#   2. Drive copies: cs3's adapter (drc run3/final, sha1 072eadbc), lab27/r5 (harness_r5), step 5 (scripts, cs3_ref, data),
#      s6_xfer (T1pub held-out file, cs3's 12 stored T1pub held-out episodes), s6_fill (the 237 extra states), t1c_xfer.
#   3. harness_t1c from r5/harness_r5 + T1pub family (setup_t1c_orch.sh's harness step, same checks).
#   4. step 7 files from git (src/lab27_step7 = branch claude/upbeat-bassi-bb4a89), install_s7.sh's steps with the
#      recovered sources; MD5SUMS_s7 written anew.
#   5. waits for the rows rebuilt on drc (gdrive:dopt_backup/recovery_20261214/lab27: step-6 rows, step-7 rows, step-7
#      score), pulls and checks them (sha1), so that lab27s7_train.sh starts at its training step.
#   6. installs stages 94 and 95 (temp name + mv).
# Nothing existing is overwritten (tar --skip-old-files, rclone copy --ignore-existing); the lost run's leftover
# step7/LOG.txt is moved to step7/LOG.txt.lost_run_20261214. Every step skips when its marker exists (rerun resumes).
# Exit: 0 installed; 75 chain USR1 while waiting (resumable); 4 a check failed (see RECOVERY_LOG.txt).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; L=$R9/lab27; S2=$L/step2; S5=$L/step5; S6=$L/step6; S7=$L/step7; X=$L/t1c
HS=$HOME/dopt_stack; SRC=$HS/src; G=gdrive:dopt_backup; RC=/usr/bin/rclone; D=$W/dopt_sft; MK=$HS/markers
LOG=$HS/RECOVERY_LOG.txt
RF="--transfers 8 --checkers 16 --contimeout 20s --timeout 300s --retries 5 --low-level-retries 20 -q"
log() { echo "=== $(date '+%F %T') [93r_restore] $*" | tee -a $LOG; }
die() { log "ABORT: $*"; exit 4; }
mkdir -p $MK $L $HS/src
log "start on $(hostname -s) job ${SLURM_JOB_ID:-none}"
START=/tmp/93r_start_${SLURM_JOB_ID:-$$}; touch $START

# 0. the lost run's leftover log
if [ -f $S7/LOG.txt ] && [ ! -e $S7/MD5SUMS_s7 ] && [ ! -e $S7/LOG.txt.lost_run_20261214 ]; then
  mv $S7/LOG.txt $S7/LOG.txt.lost_run_20261214 && log "moved the lost run's step7/LOG.txt to LOG.txt.lost_run_20261214"
fi

# 1. tarballs (streamed from Drive, nothing stored)
if [ ! -e $MK/tar_lab27 ]; then
  $RC cat $G/orchard/project/dopt_b1_9b/wipe_20261213/lab27_20261213.tar | tar -x -C $W --skip-old-files \
    --exclude='dopt_b1_9b/lab27/run' --exclude='dopt_b1_9b/lab27/run[234]' --exclude='dopt_b1_9b/lab27/run_drc' \
    --exclude='dopt_b1_9b/lab27/run[23]_drc' --exclude='dopt_b1_9b/lab27/r5' 2> $HS/tar_lab27.err
  rc=$?; [ $rc -eq 0 ] || die "lab27 tar rc $rc ($(tail -2 $HS/tar_lab27.err | tr '\n' ' '))"
  touch $MK/tar_lab27; log "lab27 tar of 12-13 extracted (without run*, r5): $(find $L -type f | wc -l) files, $(du -sh $L | cut -f1)"
fi
if [ ! -e $MK/tar_code ]; then
  $RC cat $G/orchard/project/dopt_b1_9b/wipe_20261213/code_adapters_20261213.tar | tar -x -C $W --skip-old-files --keep-directory-symlink \
    --exclude='dopt_b1_9b/rl9beval_orch/drc/rl9beval/adapters' --exclude='dopt_b1_9b/cap5fv_prep' --exclude='dopt_sft/stages' \
    --exclude='dopt_sft/logs' --exclude='dopt_sft/rows_kept' --exclude='dopt_sft/pending' --exclude='dopt_sft/LOG.txt' \
    --exclude='dopt_sft/chain*' 2> $HS/tar_code.err
  rc=$?; [ $rc -eq 0 ] || die "code tar rc $rc ($(tail -2 $HS/tar_code.err | tr '\n' ' '))"
  touch $MK/tar_code; log "code tar of 12-13 extracted (harness, impl, rl9beval_orch without adapters, dopt_sft/code): $(du -sh $R9/rl9beval_orch $R9/harness $R9/impl 2>/dev/null | tr '\n' ' ')"
fi
[ "$(md5sum < $D/code/usr1_boundary.sh | cut -c1-8)" = 4ca57023 ] || die "dopt_sft/code/usr1_boundary.sh md5 $(md5sum < $D/code/usr1_boundary.sh | cut -c1-8), 4ca57023 expected"
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) || die "MD5SUMS_s2 check failed"
log "usr1_boundary.sh md5 4ca57023; step2 MD5SUMS_s2 ok ($(wc -l < $S2/MD5SUMS_s2) files)"

# 2. Drive copies
if [ ! -e $MK/drive1 ]; then
  mkdir -p $R9/adapters/run3/final
  $RC copy $G/drc/home/dopt_9b/run3/final $R9/adapters/run3/final --ignore-existing $RF || die "pull cs3 adapter"
  $RC copy $G/orchard/home/lab27r5/r5 $L/r5 --ignore-existing --exclude '__pycache__/**' $RF || die "pull r5"
  $RC copy $G/orchard/home/lab27s5/full $S5 --ignore-existing --exclude 'bc/**' --exclude 'src/**' --exclude 'work/run/**' \
    --exclude 'work/rows/**' --exclude 'work/score_r5/**' --exclude 'work/keep/final/**' --exclude 'rev2/**' --exclude 'check_A*/**' $RF || die "pull step5"
  $RC copy $G/lab27/s6_xfer $L/s6_xfer --ignore-existing $RF || die "pull s6_xfer"
  $RC copy $G/lab27/s6_fill $L/s6fill --ignore-existing $RF || die "pull s6_fill"
  $RC copy $G/lab27/t1c_xfer $X/xfer_drive --ignore-existing $RF || die "pull t1c_xfer"
  $RC copy $G/orchard/home/lab27s6/keep $S6/work/keep --ignore-existing --exclude 'final/**' $RF || die "pull lab27s6/keep"
  touch $MK/drive1
fi
A1=$(sha1sum < $R9/adapters/run3/final/adapter_model.safetensors | cut -d' ' -f1)
[ "$A1" = 072eadbc1d5d2c8d522f425108648031b1445b63 ] || die "cs3 adapter sha1 $A1"
log "cs3 adapter adapters/run3/final sha1 $A1 (Drive drc/home/dopt_9b/run3/final); r5 $(find $L/r5 -type f | wc -l) files, step5 $(find $S5 -type f | wc -l) files"

# 3. step 6's data and cs3 reference (from s6_xfer), harness_t1c
mkdir -p $S6/data $S6/cs3_ref/T1pub
[ -e $S6/data/T1pub_heldout_0e77b22a.jsonl ] || cp $L/s6_xfer/data/heldout.jsonl $S6/data/T1pub_heldout_0e77b22a.jsonl
[ "$(md5sum < $S6/data/T1pub_heldout_0e77b22a.jsonl | cut -c1-8)" = 0e77b22a ] || die "T1pub held-out file md5 $(md5sum < $S6/data/T1pub_heldout_0e77b22a.jsonl | cut -c1-8)"
cp -n -p $L/s6_xfer/cs3_T1pub_heldout/*.jsonl $S6/cs3_ref/T1pub/
[ $(ls $S6/cs3_ref/T1pub/*__s[012].jsonl | wc -l) -eq 12 ] || die "cs3 T1pub held-out episodes: $(ls $S6/cs3_ref/T1pub | wc -l)"
H5=$L/r5/harness_r5; H=$X/harness_t1c; U=$SRC/t1pub_orch_up
sed -i 's/\r$//' $U/*.sh $U/*.py $U/t1pub_analog/*.py $SRC/lab27_step7/*.sh $SRC/lab27_step7/*.py $SRC/lab27_step7/*.yaml
if [ ! -e $H ]; then
  [ "$(cat $H5/COMMIT)" = 55159df ] && [ "$(md5sum < $H5/dopt/families/__init__.py | cut -c1-8)" = 064d226e ] \
    || die "harness_r5 COMMIT $(cat $H5/COMMIT) / registry md5 $(md5sum < $H5/dopt/families/__init__.py | cut -c1-8) (55159df / 064d226e expected)"
  [ "$(md5sum < $U/t1pub_analog/env.py | cut -c1-8)" = 994a1c73 ] || die "t1pub_analog env.py md5"
  mkdir -p $X; rm -rf $H.tmp && cp -a $H5 $H.tmp && find $H.tmp -name __pycache__ -type d -prune -exec rm -rf {} +
  mkdir -p $H.tmp/dopt/families/t1pub_analog
  cp $U/t1pub_analog/env.py $U/t1pub_analog/__init__.py $H.tmp/dopt/families/t1pub_analog/
  cp $U/families_init_t1c.py $H.tmp/dopt/families/__init__.py
  diff <(sed 's/, "T1pub": "T1pub_analog"//' $H.tmp/dopt/families/__init__.py | grep -v 'T1pub_analog\|AnalogGym amplifiers as published') \
       $H5/dopt/families/__init__.py > /dev/null || die "registry differs from harness_r5's beyond the T1pub lines"
  mv $H.tmp $H
fi
[ "$(cat $H/COMMIT)" = 55159df ] || die "harness_t1c COMMIT"
log "harness_t1c in place (55159df + T1pub; $(find $H -type f | wc -l) files)"

# 4. step 7 files (install_s7.sh's steps)
U7=$SRC/lab27_step7
if [ ! -e $S7/MD5SUMS_s7 ]; then
  mkdir -p $S7/data $S7/cs3_ref/T1pub $S7/logs
  cp $S6/data/T1pub_heldout_0e77b22a.jsonl $S7/data/
  cp -p $S6/cs3_ref/T1pub/* $S7/cs3_ref/T1pub/
  cp $L/s6fill/states_rest_after375.jsonl $S7/data/states_x237.jsonl
  [ "$(md5sum < $S7/data/states_x237.jsonl | cut -c1-8)" = a0e02660 ] || die "states_x237 md5"
  (cd $U7 && cp lab27s7_train.sh eval_lab27s7.sh readouts_s7.sh build_rows_t1c.py t1c_yield.py cfg_s7.yaml make_measure_s7.sh install_s7.sh $S7/)
  [ "$(md5sum < $S5/measure_orch_lab27s5.sh | cut -d' ' -f1)" = "$(cut -d' ' -f1 $S5/measure_orch_lab27s5.sh.md5)" ] || die "step5 measure_orch_lab27s5.sh differs from its .md5"
  bash $S7/make_measure_s7.sh > $S7/logs/make_measure_s7.out 2>&1 || die "make_measure_s7.sh ($(tail -1 $S7/logs/make_measure_s7.out))"
  for f in $S7/lab27s7_train.sh $S7/eval_lab27s7.sh $S7/readouts_s7.sh $S7/measure_orch_lab27s7.sh $U7/94_lab27s7_train_9b.sh $U7/95_evallab27s7_9b.sh; do bash -n $f || die "syntax $f"; done
  for f in readout_s5.py pair_s5.py pair3_fam.py; do [ -s $S5/$f ] || die "step5/$f missing"; done
  (cd $S7 && md5sum lab27s7_train.sh eval_lab27s7.sh readouts_s7.sh build_rows_t1c.py t1c_yield.py cfg_s7.yaml \
     measure_orch_lab27s7.sh make_measure_s7.sh data/T1pub_heldout_0e77b22a.jsonl data/states_x237.jsonl \
     > .MD5SUMS_s7.new && mv .MD5SUMS_s7.new MD5SUMS_s7 && md5sum -c --quiet MD5SUMS_s7) || die "MD5SUMS_s7"
fi
log "step 7 files in place: $(tr '\n' ' ' < $S7/MD5SUMS_s7 | cut -c1-900)"

# 5. rows rebuilt on drc
GR=$G/recovery_20261214/lab27
T0=$(date +%s)
until $RC lsf $GR/s7/score/summary.json 2>/dev/null | grep -q summary.json && $RC lsf $GR/step7/work/rows/SHA1SUMS 2>/dev/null | grep -q SHA1SUMS; do
  [ -e $D/USR1 ] && [ $D/USR1 -nt $START ] && { log "chain USR1 while waiting for the rows: exit 75"; rm -f $START; exit 75; }
  [ -e $HS/STOP_93r ] && { log "STOP_93r: exit 0 without installing"; exit 0; }
  [ $(( ($(date +%s) - T0) % 1200 )) -lt 125 ] && log "waiting for the rebuilt rows on Drive ($GR) ..."
  sleep 120
done
P=; while :; do Q=$($RC size $GR/s7/score --json 2>/dev/null); [ -n "$Q" ] && [ "$Q" = "$P" ] && break; P=$Q; sleep 45; done   # the score directory is the last one pushed: wait until its size stands still
mkdir -p $S6/work/rows $S7/work/rows $S7/work/score_t1c.tmp
$RC copy $GR/step6/work/rows $S6/work/rows --ignore-existing $RF || die "pull step-6 rows"
$RC copy $GR/step7/work/rows $S7/work/rows.tmp $RF || die "pull step-7 rows"
$RC copy $GR/s7/score $S7/work/score_t1c.tmp $RF || die "pull step-7 score"
(cd $S6/work/rows && sha1sum -c --quiet <(grep -v 'rows_s5.jsonl$' SHA1SUMS)) || die "step-6 rows sha1"
(cd $S7/work/rows.tmp && sha1sum -c --quiet <(grep -v 'rows_s6.jsonl$' SHA1SUMS)) || die "step-7 rows sha1"
[ "$(awk '$2 == "rows_s6.jsonl" {print $1}' $S7/work/rows.tmp/SHA1SUMS)" = "$(sha1sum < $S6/work/rows/rows_s6.jsonl | cut -d' ' -f1)" ] || die "rows_s6.jsonl differs from the one step-7 rows were built on"
[ -s $S7/work/score_t1c.tmp/summary.json ] || die "step-7 score summary.json missing"
[ -e $S7/work/score_t1c ] || mv $S7/work/score_t1c.tmp $S7/work/score_t1c
[ -e $S7/work/rows ] && rmdir $S7/work/rows 2>/dev/null; [ -e $S7/work/rows ] || mv $S7/work/rows.tmp $S7/work/rows
N6=$(wc -l < $S6/work/rows/rows_s6.jsonl); N7=$(wc -l < $S7/work/rows/rows_s7.jsonl); NT=$(wc -l < $S7/work/rows/t1c/rows_t1c.jsonl)
log "rows in place: rows_s6.jsonl $N6 lines; rows_s7.jsonl $N7 lines = $N6 + 4 x $NT; $(( (N7 + 15) / 16 )) steps of 16; SHA1SUMS $(tr '\n' ' ' < $S7/work/rows/SHA1SUMS)"
cmp -s $S6/work/rows/SHA1SUMS $S6/work/keep/SHA1SUMS && log "step-6 rows identical to the lost run's (SHA1SUMS = Drive lab27s6/keep/SHA1SUMS)" \
  || log "step-6 rows SHA1SUMS differ from the lost run's: rebuilt $(tr '\n' ' ' < $S6/work/rows/SHA1SUMS) | lost run $(tr '\n' ' ' < $S6/work/keep/SHA1SUMS)"

# 6. stages 94 and 95
for s in 94_lab27s7_train_9b 95_evallab27s7_9b; do
  [ -e $D/stages/$s.sh ] && { log "$s.sh already installed"; continue; }
  cp $U7/$s.sh $D/stages/.$s.tmp && chmod +x $D/stages/.$s.tmp && mv $D/stages/.$s.tmp $D/stages/$s.sh
  cp $U7/$s.sh $S7/$s.sh.installed
  log "installed $s.sh md5 $(md5sum < $D/stages/$s.sh | cut -c1-8)"
done
rm -f $START
log "done"
exit 0

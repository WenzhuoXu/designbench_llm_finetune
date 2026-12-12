#!/bin/bash
# Install of the chain USR1-boundary repair (coordinator 12-12, after the 06:41 boundary of job 184958); FIX_NOTE.md says
# what each file does. Run on the Orchard login node from the staging dir /project/community/wxu2/chain_boundary_20261212:
#   bash install.sh                      files: helper, stages 73 / 74 (+ step2 copies, MD5SUMS_s2), stage 72 once it is not
#                                        running (deferred while it runs: run again later), chain_v3.sh
#   bash install.sh --replace-successor  also replaces the pending successor 185438 (slurm holds the old chain script for it)
#                                        by a new submission of the repaired chain_v3.sh with the same dependency
#                                        (afterany:185083)
# Every file is checked against its expected old (or already installed new) md5 and written by temp name + mv, never in
# place. Nothing a running job reads is rewritten: the running chain 185083 executes slurm's stored copy of its batch script
# (/var/spool/slurmd/job185083/slurm_script), dopt_sft/chain_v3.sh is read only by the next sbatch of a successor; a stage
# file is replaced only while that stage is not running; MD5SUMS_s2 is read at the start of stages 72 and 73 only.
set -euo pipefail
W=/project/community/wxu2; D=$W/dopt_sft; S2=$W/dopt_b1_9b/lab27/step2; H=$(cd "$(dirname "$0")" && pwd)
OLD_SUCC=185438; RUNNING_CHAIN=185083
for f in chain_v3.sh usr1_boundary.sh 72_lab27s2_train_9b.sh 73_evallab27s2_9b.sh 74_lab27r3_9b.sh; do sed -i 's/\r$//' $H/$f; done
(cd $H && md5sum -c --quiet MD5SUMS) || { echo "ABORT: staging md5 mismatch"; exit 2; }
md5() { md5sum < "$1" | cut -d' ' -f1; }
# state of a target: old (install), new (already installed: skip), other (abort)
state() { local m; m=$(md5 "$1"); [ "$m" = "$2" ] && { echo old; return; }; [ "$m" = "$(md5 "$3")" ] && { echo new; return; }; echo other; }
put() { cp "$1" "$2.new_20261212"; chmod "$3" "$2.new_20261212"; mv -f "$2.new_20261212" "$2"; echo "installed $2 ($(md5 "$2" | cut -c1-12))"; }
inst() {   # inst SRC TARGET OLD_MD5 MODE
  case $(state "$2" "$3" "$1") in
    old) put "$1" "$2" "$4";; new) echo "already installed: $2";;
    *) echo "ABORT: $2 is neither the expected old version ($3) nor the new one"; exit 3;;
  esac
}
running=$(grep -E ' stage [^ ]+ (START|END|FAILED|stopped)' $D/LOG.txt | tail -1 | sed -n 's/.* stage \([^ ]*\) START$/\1/p')
echo "running stage: ${running:-none}"
# 1. helper (new file)
[ -e $D/code/usr1_boundary.sh ] && [ "$(md5 $D/code/usr1_boundary.sh)" != "$(md5 $H/usr1_boundary.sh)" ] \
  && { echo "ABORT: a different $D/code/usr1_boundary.sh exists"; exit 3; }
[ -e $D/code/usr1_boundary.sh ] && echo "already installed: $D/code/usr1_boundary.sh" || put $H/usr1_boundary.sh $D/code/usr1_boundary.sh 644
# 2. stages (each only while it is not running), their step2 copies, MD5SUMS_s2
declare -A OLD=([72_lab27s2_train_9b]=a92cf05732ddf900b684861718780275 [73_evallab27s2_9b]=67f1b3e540803b842ceceb26b165159c
                [74_lab27r3_9b]=38cc0864e58d47f8dc997e64c684091e)
deferred=
for n in 72_lab27s2_train_9b 73_evallab27s2_9b 74_lab27r3_9b; do
  if [ "$running" = "$n" ]; then deferred="$deferred $n"; echo "deferred (running now): $n"; continue; fi
  inst $H/$n.sh $D/stages/$n.sh ${OLD[$n]} 755
  inst $H/$n.sh $S2/$n.sh ${OLD[$n]} 755
  if grep -q "^${OLD[$n]}  $n.sh\$" $S2/MD5SUMS_s2; then
    sed "s/^${OLD[$n]}  $n.sh\$/$(md5 $H/$n.sh)  $n.sh/" $S2/MD5SUMS_s2 > $S2/MD5SUMS_s2.new_20261212
    [ -e $S2/MD5SUMS_s2.bak_20261212 ] || cp -p $S2/MD5SUMS_s2 $S2/MD5SUMS_s2.bak_20261212
    mv -f $S2/MD5SUMS_s2.new_20261212 $S2/MD5SUMS_s2
    echo "MD5SUMS_s2: $n.sh line updated"
  fi
done
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) && echo "MD5SUMS_s2 ok"
# 3. chain_v3.sh (read only by the next sbatch of a successor)
[ -e $D/chain_v3.sh.bak_20261212 ] || cp -p $D/chain_v3.sh $D/chain_v3.sh.bak_20261212
inst $H/chain_v3.sh $D/chain_v3.sh cfd0688564eb314a6ffa37c513e1382a 644
for f in $D/chain_v3.sh $D/code/usr1_boundary.sh $D/stages/7[234]_*.sh; do bash -n $f; done && echo "syntax ok"
# 4. the pending successor (only with --replace-successor)
if [ "${1:-}" = "--replace-successor" ]; then
  st=$(squeue -h -j $OLD_SUCC -o '%T %j %E' 2>/dev/null || true)
  case "$st" in
    "PENDING dopt_sft_chain afterany:${RUNNING_CHAIN}"*)
      scancel $OLD_SUCC
      nj=$(sbatch --parsable --dependency=afterany:$RUNNING_CHAIN $D/chain_v3.sh)
      echo "$(date '+%F %T') replaced the pending successor $OLD_SUCC (old chain script held by slurm) by $nj (chain_v3.sh 12-12, afterany:$RUNNING_CHAIN)" | tee -a $D/LOG.txt;;
    *) echo "successor $OLD_SUCC not replaced: state '$st'";;
  esac
fi
[ -n "$deferred" ] && echo "DEFERRED:$deferred (run install.sh again after the stage has ended)" || true

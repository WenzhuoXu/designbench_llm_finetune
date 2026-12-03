#!/bin/bash
#SBATCH -p preempt
#SBATCH --qos=preempt_qos
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -A ccm
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 01:30:00
#SBATCH -J env_restore_trial
#SBATCH -o /home/wxu2/envkit/logs/env_restore_trial_%j.out
# Run restore_envs.sh from Drive into a scratch root (never the live paths) and time it, then compare every
# restored file with the archive (tar --compare: content, mode, mtime, links).
set -uo pipefail
STAMP=${STAMP:-20261203}
ROOT=${ROOT:-/project/community/wxu2/env_restore_test/$STAMP}
case $ROOT in /project/community/wxu2|/project/community/wxu2/) echo "refusing the live root"; exit 2;; esac
[ -e $ROOT ] && { echo "$ROOT exists; pick a fresh ROOT"; exit 2; }
STAGE=/tmp/env_restore_stage_${SLURM_JOB_ID:-$$}
t0=$(date +%s)
bash $HOME/envkit/restore_envs.sh --root $ROOT --stamp $STAMP --stage $STAGE; rc=$?
echo "restore_envs.sh rc=$rc wall $(( $(date +%s) - t0 )) s"
[ $rc -eq 0 ] || exit $rc
for a in kshot verl repo_verl; do
  n=$(zstd -dc $STAGE/$a.tar.zst | tar --compare -f - -C $ROOT 2>&1 | tee /tmp/cmp_$a.txt | wc -l)
  echo "compare $a: $n differing entries"; head -5 /tmp/cmp_$a.txt
done
echo "restored tree: $(du -sh $ROOT/envs/kshot $ROOT/envs/verl $ROOT/repo_verl | tr '\t\n' ': ')"
rm -rf $STAGE
echo "TRIAL END $(date '+%F %T')"

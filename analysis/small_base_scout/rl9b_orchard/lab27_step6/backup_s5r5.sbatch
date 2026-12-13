#!/bin/bash
#SBATCH -J bk_s5r5
#SBATCH -p general
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 06:00:00
#SBATCH -o /project/community/wxu2/dopt_b1_9b/lab27/step6/logs/backup_s5r5_%j.out
# Drive backup of step-5 and round-5 outputs from a compute node (coordinator 12-13 17:0x: "back up step-5 and round-5 outputs
# to Drive from the compute node while 84 runs"). gbk.sh per directory (copy, md5 check against Drive, ledger line), keep:
#   step 5: lab27/step5 without work/ and home/ (scripts, data, cs3_ref, bc, rev2, check_A*, logs), and work/{rows, run,
#           score_r5, meas, keep} plus its logs (work/cache = compiler caches, not copied) -> orchard/home/lab27s5/full/...
#   round 5: lab27/run5, lab27/r5work, lab27/r5 and lab27/states_lab27_r5.jsonl -> orchard/home/lab27r5/...
set -u
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; S5=$L/step5; G=$HOME/bin/gbk.sh
export RCLONE=/usr/bin/rclone
echo "$(date '+%F %T') start on $(hostname -s) job ${SLURM_JOB_ID:-?}"
fail=0
for d in $(cd $S5 && ls -A | grep -vx 'work\|home'); do
  $G $S5/$d orchard/home/lab27s5/full/$d keep || fail=$((fail + 1))
done
for d in rows run score_r5 meas keep build_rows.log score_r5.log train_params.env trainer.log TRAIN_DONE; do
  [ -e $S5/work/$d ] && { $G $S5/work/$d orchard/home/lab27s5/full/work/$d keep || fail=$((fail + 1)); }
done
for d in run5 r5work r5 states_lab27_r5.jsonl; do
  [ -e $L/$d ] && { $G $L/$d orchard/home/lab27r5/$d keep || fail=$((fail + 1)); }
done
echo "$(date '+%F %T') end: $fail gbk.sh failures"
exit $fail

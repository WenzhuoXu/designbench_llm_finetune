#!/bin/bash
# Orchard wipe (~12-14) backup of what the lab27 line needs and Drive does not hold yet (coordinator 12-13 04:1x).
# Runs on the chain job's compute node (srun --overlap --jobid 185083). Two tarballs in $HOME (579 G free), each sent with
# ~/bin/gbk.sh (md5-checked, ledger row) to gdrive:dopt_backup/orchard/project/dopt_b1_9b/wipe_20261213/, then the tarball
# in $HOME is removed; the /project/community copies stay (stages read them).
#  A lab27_20261213.tar: dopt_b1_9b/lab27 without
#      step*/work/run and step*/work/cache (training run dirs and token caches; each step's final adapter is in keep/),
#      step2-4/work/keep, step2-3/work/meas, r4work/gen, r4work/pool, score_184828 (on Drive already),
#      step4/work/meas, run5, r5work (stages 80/81 are writing them; backed up when they end), __pycache__.
#  B code_adapters_20261213.tar: dopt_b1_9b/{harness, impl, cap5fv_prep/adapters, rl9beval_orch without drc/rl9beval/merged_*
#      and drc/tmp} and /project/community/wxu2/dopt_sft (stages, chain scripts, code, rows_kept).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; O=$HOME/bk_b19b_20261213; REL=orchard/project/dopt_b1_9b/wipe_20261213
mkdir -p $O; cd $W
log() { echo "$(date '+%F %T') $*" | tee -a $O/LOG.txt; }
log "start on $(hostname -s); /project/community free $(df -h $W | tail -1 | awk '{print $4}')"
tar -cf $O/code_adapters_20261213.tar \
  --exclude='dopt_b1_9b/rl9beval_orch/drc/rl9beval/merged_*' --exclude='dopt_b1_9b/rl9beval_orch/drc/tmp' --exclude='__pycache__' \
  dopt_b1_9b/harness dopt_b1_9b/impl dopt_b1_9b/cap5fv_prep/adapters dopt_b1_9b/rl9beval_orch dopt_sft 2> $O/tar_B.err
log "B tar rc=$? $(du -sh $O/code_adapters_20261213.tar | cut -f1) ($(wc -l < $O/tar_B.err) tar messages)"
tar -tf $O/code_adapters_20261213.tar > $O/code_adapters_20261213.list
~/bin/gbk.sh $O/code_adapters_20261213.tar $REL/code_adapters_20261213.tar keep >> $O/LOG.txt 2>&1
~/bin/gbk.sh $O/code_adapters_20261213.list $REL/code_adapters_20261213.list keep >> $O/LOG.txt 2>&1
tar -cf $O/lab27_20261213.tar \
  --exclude='dopt_b1_9b/lab27/step*/work/run' --exclude='dopt_b1_9b/lab27/step*/work/cache' --exclude='dopt_b1_9b/lab27/step*/work/keep' \
  --exclude='dopt_b1_9b/lab27/step2/work/meas' --exclude='dopt_b1_9b/lab27/step3/work/meas' --exclude='dopt_b1_9b/lab27/step4/work/meas' \
  --exclude='dopt_b1_9b/lab27/r4work/gen' --exclude='dopt_b1_9b/lab27/r4work/pool' --exclude='dopt_b1_9b/lab27/score_184828' \
  --exclude='dopt_b1_9b/lab27/run5' --exclude='dopt_b1_9b/lab27/r5work' --exclude='__pycache__' \
  dopt_b1_9b/lab27 2> $O/tar_A.err
log "A tar rc=$? $(du -sh $O/lab27_20261213.tar | cut -f1) ($(wc -l < $O/tar_A.err) tar messages)"
tar -tf $O/lab27_20261213.tar > $O/lab27_20261213.list
~/bin/gbk.sh $O/lab27_20261213.tar $REL/lab27_20261213.tar keep >> $O/LOG.txt 2>&1
~/bin/gbk.sh $O/lab27_20261213.list $REL/lab27_20261213.list keep >> $O/LOG.txt 2>&1
grep -E "DONE .*check=" $O/LOG.txt | tail -4
n=$(grep -E "DONE .*(code_adapters|lab27)_20261213\.tar .*check=ok" $O/LOG.txt | sort -u | wc -l)   # (the 12-13 run tee-d the DONE lines into LOG.txt first and counted 4; tarballs removed by hand after both checks)
log "tarballs md5-checked on Drive: $n of 2"
[ "$n" -eq 2 ] && { rm -f $O/code_adapters_20261213.tar $O/lab27_20261213.tar; log "home tarballs removed"; touch $O/BK_DONE; }

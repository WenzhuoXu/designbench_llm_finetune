#!/bin/bash
# Orchard pre-wipe, part 3 (coordinator 12-13 04:5x): raw records of the ended RL stages as one tarball per run
# (bk2's per-file copy ran at ~3.6 files/s against ~50k+ files). On the chain node (srun --overlap --jobid 185083).
# Each tarball holds <run>/rollouts_gpg, <run>/fallback, <run>/vf where present; gbk.sh md5-checks it on Drive
# (gdrive:dopt_backup/orchard/project/dopt_b1_9b/wipe_20261213/records_<run>.tar, with its file list), then the
# tarball in $HOME is removed. Cluster copies are kept.
set -uo pipefail
W=/project/community/wxu2; O=$HOME/bk_b19b_20261213; REL=orchard/project/dopt_b1_9b/wipe_20261213
log() { echo "$(date '+%F %T') $*" | tee -a $O/LOG3.txt; }
cd $W
for r in run1 run2 run2k cap1 cap2 cap3 cap4v cap5fv cap5fv2; do
  P=(); for d in rollouts_gpg fallback vf; do [ -d dopt_b1_9b/$r/$d ] && P+=(dopt_b1_9b/$r/$d); done
  [ ${#P[@]} -gt 0 ] || continue
  F=$O/records_$r.tar
  tar -cf $F "${P[@]}" 2> $O/tar_$r.err; rc=$?
  tar -tf $F > $O/records_$r.list
  log "$r: tar rc=$rc $(du -sh $F | cut -f1), $(grep -vc '/$' $O/records_$r.list) files (${P[*]})"
  ~/bin/gbk.sh $F $REL/records_$r.tar keep > $O/gbk_$r.log 2>&1
  ~/bin/gbk.sh $O/records_$r.list $REL/records_$r.list keep >> $O/gbk_$r.log 2>&1
  if grep -q "DONE $F .*check=ok" $O/gbk_$r.log; then rm -f $F; log "$r: on Drive, md5 ok; home tarball removed"
  else log "$r: Drive check FAILED (tarball kept at $F)"; fi
done
log "end"; touch $O/BK3_DONE

#!/bin/bash
# install_p4.sh: installs the path's end-of-line reading (stage 98e_evalpath_9b) behind 98d. New files only, each by
# temp name + mv; the prep files first, the stage file last. Nothing installed is edited.
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; TP=$R9/t4d1p_prep; S=$W/dopt_sft/stages
U=$(cd "$(dirname "$0")" && pwd); O=$U/out
say() { echo "$(date '+%F %T') [install p4] $*"; }
for f in $O/eval_path.sh $O/98e_evalpath_9b.sh $U/readouts_path.sh; do
  [ -s $f ] || { say "ABORT: $f missing"; exit 1; }
  ! grep -q $'\r' $f || { say "ABORT: CR characters in $f"; exit 1; }
  bash -n $f
done
for t in $TP/eval_path.sh $TP/readouts_path.sh $TP/MD5SUMS_path $S/98e_evalpath_9b.sh $S/98e_evalpath_9b.done $S/98e_evalpath_9b.failed $R9/path_eval; do
  [ ! -e $t ] || { say "ABORT: $t exists"; exit 1; }
done
(cd $TP && md5sum -c --quiet MD5SUMS_stage_p); (cd $P && md5sum -c --quiet MD5SUMS_evalk2)
snap() { { md5sum $(ls $S/*.sh | grep -v 98e_evalpath_9b.sh) $(find $TP -maxdepth 1 -type f ! -name eval_path.sh ! -name readouts_path.sh ! -name 'MD5SUMS_path*' | LC_ALL=C sort) $P/*.sh $P/*.env $P/*.md5 2>/dev/null || true; } | md5sum; }
BEFORE=$(snap)
put() { cp $1 $2.tmp_p4; chmod 755 $2.tmp_p4; mv $2.tmp_p4 $2; }
put $O/eval_path.sh $TP/eval_path.sh
put $U/readouts_path.sh $TP/readouts_path.sh
(cd $TP && md5sum eval_path.sh readouts_path.sh ../rs1_prep/measure_orch_rs1.sh ../lab27/step5/data/T2pub_v1_heldout_lab.jsonl \
   ../lab27/step5/readout_s5.py ../lab27/step5/pair_s5.py ../lab27/step5/pair3_fam.py > MD5SUMS_path.tmp_p4 \
   && [ "$(wc -l < MD5SUMS_path.tmp_p4)" -eq 7 ] && mv MD5SUMS_path.tmp_p4 MD5SUMS_path && md5sum -c --quiet MD5SUMS_path)
put $O/98e_evalpath_9b.sh $S/98e_evalpath_9b.sh
cmp $O/eval_path.sh $TP/eval_path.sh; cmp $U/readouts_path.sh $TP/readouts_path.sh; cmp $O/98e_evalpath_9b.sh $S/98e_evalpath_9b.sh
say "installed copies equal the built files"
AFTER=$(snap)
[ "$AFTER" = "$BEFORE" ] && say "existing files unchanged" || { say "WARNING: an existing file's md5 changed"; }
say "chain order from here: $(ls $S/*.sh | LC_ALL=C sort | while read f; do b=$(basename $f .sh); [ -e $S/$b.done ] || [ -e $S/$b.failed ] || printf '%s ' $b; done)"
md5sum $S/98e_evalpath_9b.sh $TP/eval_path.sh $TP/readouts_path.sh $TP/MD5SUMS_path

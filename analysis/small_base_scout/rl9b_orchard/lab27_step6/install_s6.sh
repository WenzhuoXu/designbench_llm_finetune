#!/bin/bash
# lab27 step 6, install of stages 85 (T1pub score + rows + training) and 86 (T1pub held-out, paired with cs3) behind stage 84
# (coordinator 12-13 17:0x). Files from lab27/s6_upload; the held-out file and cs3's 12 stored T1pub held-out episodes from
# gdrive:dopt_backup/lab27/s6_xfer (drc t1pub/data/ord_0942/heldout.jsonl, md5 0e77b22a; drc t1pub/meas_cs3 j3525), checked
# with rclone check; stages by temp name + mv.
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; S6=$L/step6; U=$L/s6_upload; D=$W/dopt_sft
cd $U && sed -i 's/\r$//' *.sh *.py *.yaml
[ -e $S6/MD5SUMS_s6 ] && { echo "ABORT: $S6/MD5SUMS_s6 exists"; exit 1; }
mkdir -p $S6/data $S6/cs3_ref/T1pub $S6/logs
rclone copy gdrive:dopt_backup/lab27/s6_xfer/data/heldout.jsonl $S6/data/xfer -q
mv $S6/data/xfer/heldout.jsonl $S6/data/T1pub_heldout_0e77b22a.jsonl && rmdir $S6/data/xfer
[ "$(md5sum < $S6/data/T1pub_heldout_0e77b22a.jsonl | cut -c1-8)" = 0e77b22a ] || { echo "ABORT: held-out md5"; exit 2; }
rclone copy gdrive:dopt_backup/lab27/s6_xfer/cs3_T1pub_heldout $S6/cs3_ref/T1pub -q
rclone check $S6/cs3_ref/T1pub gdrive:dopt_backup/lab27/s6_xfer/cs3_T1pub_heldout -q
[ $(ls $S6/cs3_ref/T1pub/*__s[012].jsonl | wc -l) -eq 12 ] || { echo "ABORT: cs3 episodes"; exit 2; }
cp lab27s6_train.sh eval_lab27s6.sh readouts_s6.sh build_rows_t1c.py t1c_yield.py cfg_s6.yaml make_measure_s6.sh install_s6.sh $S6/
bash $S6/make_measure_s6.sh
for f in $S6/lab27s6_train.sh $S6/eval_lab27s6.sh $S6/readouts_s6.sh $S6/measure_orch_lab27s6.sh $U/85_lab27s6_train_9b.sh $U/86_evallab27s6_9b.sh; do bash -n $f; done
for f in readout_s5.py pair_s5.py pair3_fam.py; do [ -s $L/step5/$f ] || { echo "ABORT: step5/$f missing"; exit 2; }; done
(cd $S6 && md5sum lab27s6_train.sh eval_lab27s6.sh readouts_s6.sh build_rows_t1c.py t1c_yield.py cfg_s6.yaml \
   measure_orch_lab27s6.sh make_measure_s6.sh data/T1pub_heldout_0e77b22a.jsonl \
   > .MD5SUMS_s6.new && mv .MD5SUMS_s6.new MD5SUMS_s6 && md5sum -c --quiet MD5SUMS_s6 && echo s6_md5ok)
for s in 85_lab27s6_train_9b 86_evallab27s6_9b; do
  [ -e $D/stages/$s.sh ] && { echo "ABORT: $s.sh present"; exit 1; }
  cp $U/$s.sh $D/stages/.$s.tmp && chmod +x $D/stages/.$s.tmp && mv $D/stages/.$s.tmp $D/stages/$s.sh
  cp $U/$s.sh $S6/$s.sh.installed
  echo "installed $s.sh $(date '+%F %T') md5 $(md5sum < $D/stages/$s.sh | cut -c1-8)"
done
ls -la $D/stages | tail -6; cat $S6/MD5SUMS_s6

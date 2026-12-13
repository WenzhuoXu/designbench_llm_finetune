#!/bin/bash
# lab27 step 5, install of stages 82 (training on A + B + C) and 83 (held-out T4 v4.2 + T2pub, paired with cs3) behind
# stage 81 (12-13). Files from lab27/s5_upload; s5_rev2.py and s5_rows_bc.py are the copies that built bc/ (compared, not
# replaced); stages by temp name + mv.
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; S5=$L/step5; U=$L/s5_upload; D=$W/dopt_sft
cd $U && sed -i 's/\r$//' *.sh *.py *.yaml
[ -e $S5/MD5SUMS_s5 ] && { echo "ABORT: $S5/MD5SUMS_s5 exists"; exit 1; }
[ -s $S5/bc/SHA1SUMS_bc ] && (cd $S5/bc && sha1sum -c --quiet SHA1SUMS_bc) || { echo "ABORT: groups B, C not built"; exit 2; }
for f in s5_rev2.py s5_rows_bc.py; do cmp -s $U/$f $S5/$f || { echo "ABORT: $f differs from the copy that built bc/"; exit 2; }; done
cp lab27s5_train.sh eval_lab27s5.sh readouts_s5.sh build_rows_s5.py readout_s5.py pair_s5.py cfg_s5.yaml make_measure_s5.sh install_s5.sh $S5/
bash $S5/make_measure_s5.sh
for f in $S5/lab27s5_train.sh $S5/eval_lab27s5.sh $S5/readouts_s5.sh $S5/measure_orch_lab27s5.sh $U/82_lab27s5_train_9b.sh $U/83_evallab27s5_9b.sh; do bash -n $f; done
(cd $S5 && md5sum lab27s5_train.sh eval_lab27s5.sh readouts_s5.sh build_rows_s5.py s5_rev2.py s5_rows_bc.py readout_s5.py pair_s5.py \
   cfg_s5.yaml measure_orch_lab27s5.sh make_measure_s5.sh data/T4_v42_heldout_prelim.jsonl data/T2pub_v1_heldout.jsonl \
   > .MD5SUMS_s5.new && mv .MD5SUMS_s5.new MD5SUMS_s5 && md5sum -c --quiet MD5SUMS_s5 && echo s5_md5ok)
for s in 82_lab27s5_train_9b 83_evallab27s5_9b; do
  [ -e $D/stages/$s.sh ] && { echo "ABORT: $s.sh present"; exit 1; }
  cp $U/$s.sh $D/stages/.$s.tmp && chmod +x $D/stages/.$s.tmp && mv $D/stages/.$s.tmp $D/stages/$s.sh
  cp $U/$s.sh $S5/$s.sh.installed
  echo "installed $s.sh $(date '+%F %T') md5 $(md5sum < $D/stages/$s.sh | cut -c1-8)"
done
ls -la $D/stages | tail -5; cat $S5/MD5SUMS_s5

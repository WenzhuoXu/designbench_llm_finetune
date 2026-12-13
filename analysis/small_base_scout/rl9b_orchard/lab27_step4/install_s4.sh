#!/bin/bash
# lab27 step 4, install of stages 79 (train) and 80 (held-out T4 + table of steps 4, 3, 2 vs cs3) behind stage 78
# (12-12 evening). New dir lab27/step4; stages by temp name + mv.
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; S4=$L/step4; U=$L/s4_upload; D=$W/dopt_sft
cd $U && sed -i 's/\r$//' *.sh *.py *.yaml
[ -e $S4/MD5SUMS_s4 ] && { echo "ABORT: $S4/MD5SUMS_s4 exists"; exit 1; }
mkdir -p $S4/logs
cp lab27s4_train.sh eval_lab27s4.sh tables_s4.sh build_rows_s2.py cfg_s4.yaml t4pair.py t4pair3.py readout_seed3_t4.py make_measure_s4.sh install_s4.sh $S4/
[ "$(md5sum < $S4/build_rows_s2.py | cut -c1-8)" = b651b587 ] || { echo "ABORT: build_rows_s2.py is not b651b587"; exit 2; }
[ "$(md5sum < $S4/build_rows_s2.py | cut -c1-32)" = "$(md5sum < $L/step3/build_rows_s2.py | cut -c1-32)" ] || { echo "ABORT: build_rows_s2.py differs from step 3's"; exit 2; }
for f in t4pair.py t4pair3.py readout_seed3_t4.py; do cmp -s $S4/$f $L/step3/$f || { echo "ABORT: $f differs from step 3's"; exit 2; }; done
bash $S4/make_measure_s4.sh
for f in $S4/lab27s4_train.sh $S4/eval_lab27s4.sh $S4/tables_s4.sh $S4/measure_orch_lab27s4.sh $U/79_lab27s4_train_9b.sh $U/80_evallab27s4_9b.sh; do bash -n $f; done
(cd $S4 && md5sum lab27s4_train.sh eval_lab27s4.sh tables_s4.sh build_rows_s2.py cfg_s4.yaml t4pair.py t4pair3.py readout_seed3_t4.py measure_orch_lab27s4.sh make_measure_s4.sh > .MD5SUMS_s4.new && mv .MD5SUMS_s4.new MD5SUMS_s4 && md5sum -c --quiet MD5SUMS_s4 && echo s4_md5ok)
for s in 79_lab27s4_train_9b 80_evallab27s4_9b; do
  [ -e $D/stages/$s.sh ] && { echo "ABORT: $s.sh present"; exit 1; }
  cp $U/$s.sh $D/stages/.$s.tmp && chmod +x $D/stages/.$s.tmp && mv $D/stages/.$s.tmp $D/stages/$s.sh
  cp $U/$s.sh $S4/$s.sh.installed
  echo "installed $s.sh $(date '+%F %T') md5 $(md5sum < $D/stages/$s.sh | cut -c1-8)"
done
ls -la $D/stages | tail -5; cat $S4/MD5SUMS_s4

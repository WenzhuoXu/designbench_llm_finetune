#!/bin/bash
# lab27 step 7, install of stages 94 (T1pub score of the 237 extra states + rows + training) and 95 (T1pub held-out, paired
# with cs3) behind stage 93 (coordinator 12-14 10:0x). Files from lab27/s7up; the held-out file and cs3's 12 stored T1pub
# held-out episodes copied from step 6 (step6/data, step6/cs3_ref/T1pub; checked); the 237 extra states from
# lab27/s6fill/states_rest_after375.jsonl (md5 a0e02660); stages by temp name + mv.
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; S6=$L/step6; S7=$L/step7; U=$L/s7up; D=$W/dopt_sft
cd $U && sed -i 's/\r$//' *.sh *.py *.yaml
[ -e $S7/MD5SUMS_s7 ] && { echo "ABORT: $S7/MD5SUMS_s7 exists"; exit 1; }
for s in 94_lab27s7_train_9b 95_evallab27s7_9b; do [ -e $D/stages/$s.sh ] && { echo "ABORT: $s.sh present"; exit 1; }; done
mkdir -p $S7/data $S7/cs3_ref/T1pub $S7/logs
cp $S6/data/T1pub_heldout_0e77b22a.jsonl $S7/data/
[ "$(md5sum < $S7/data/T1pub_heldout_0e77b22a.jsonl | cut -c1-8)" = 0e77b22a ] || { echo "ABORT: held-out md5"; exit 2; }
cp -p $S6/cs3_ref/T1pub/* $S7/cs3_ref/T1pub/
diff -r $S6/cs3_ref/T1pub $S7/cs3_ref/T1pub
[ $(ls $S7/cs3_ref/T1pub/*__s[012].jsonl | wc -l) -eq 12 ] || { echo "ABORT: cs3 episodes"; exit 2; }
cp $L/s6fill/states_rest_after375.jsonl $S7/data/states_x237.jsonl
[ "$(md5sum < $S7/data/states_x237.jsonl | cut -c1-8)" = a0e02660 ] || { echo "ABORT: states_x237 md5"; exit 2; }
python3 -I -c '
import json, sys
o = sorted(json.loads(l)["order"] for l in open(sys.argv[1], encoding="utf-8") if l.strip())
assert o == list(range(7000, 7237)), (len(o), o[:3], o[-3:])
print("states_x237: 237 states, orders 7000-7236")' $S7/data/states_x237.jsonl
cp lab27s7_train.sh eval_lab27s7.sh readouts_s7.sh build_rows_t1c.py t1c_yield.py cfg_s7.yaml make_measure_s7.sh install_s7.sh $S7/
bash $S7/make_measure_s7.sh
for f in $S7/lab27s7_train.sh $S7/eval_lab27s7.sh $S7/readouts_s7.sh $S7/measure_orch_lab27s7.sh $U/94_lab27s7_train_9b.sh $U/95_evallab27s7_9b.sh; do bash -n $f; done
for f in readout_s5.py pair_s5.py pair3_fam.py; do [ -s $L/step5/$f ] || { echo "ABORT: step5/$f missing"; exit 2; }; done
[ -s $S6/work/rows/rows_s6.jsonl ] && [ -e $S6/work/TRAIN_DONE ] || { echo "ABORT: step-6 rows"; exit 2; }
(cd $S7 && md5sum lab27s7_train.sh eval_lab27s7.sh readouts_s7.sh build_rows_t1c.py t1c_yield.py cfg_s7.yaml \
   measure_orch_lab27s7.sh make_measure_s7.sh data/T1pub_heldout_0e77b22a.jsonl data/states_x237.jsonl \
   > .MD5SUMS_s7.new && mv .MD5SUMS_s7.new MD5SUMS_s7 && md5sum -c --quiet MD5SUMS_s7 && echo s7_md5ok)
for s in 94_lab27s7_train_9b 95_evallab27s7_9b; do
  cp $U/$s.sh $D/stages/.$s.tmp && chmod +x $D/stages/.$s.tmp && mv $D/stages/.$s.tmp $D/stages/$s.sh
  cp $U/$s.sh $S7/$s.sh.installed
  echo "installed $s.sh $(date '+%F %T') md5 $(md5sum < $D/stages/$s.sh | cut -c1-8)"
done
ls $D/stages | tail -6; cat $S7/MD5SUMS_s7

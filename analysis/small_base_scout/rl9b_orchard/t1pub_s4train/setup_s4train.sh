#!/bin/bash
# lab27 step-4 model on the 9 T1pub train circuits (coordinator 12-13 07:0x): the source episodes of round 6's T1pub prefix
# pool. Same harness copy (t1pub/repo), solver stack (t1pub/stack, DOPT_AGFEAS) and measurement settings as cs3's T1pub
# run j3525; adapter lab27s4/final (sha1 28206962e467, as in j3540). New files only:
#  data/train.jsonl            trace t1pub_v1/train.jsonl (md5 3114ee6f, 9 circuits, all design0 infeasible)
#  code/measure_t1pub_s4.sh    measure_t1pub.sh with M default t1pub/meas_s4train, ADAPTER lab27s4/final, served name lab27s4,
#                              method lab27s4_qwen35_9b, actor ...+lab27-step4-adapter (5 changed lines)
#  code/eval_s4_t1pub_train.sh, code/readout_t1pub_s4.py, code/MD5SUMS_s4train
set -euo pipefail
W=/home/wxu/dopt_9b; T=$W/t1pub; U=$T/code_s4train
cd $U && sed -i 's/\r$//' *.sh *.py
[ "$(md5sum < $U/data/train.jsonl | cut -c1-32)" = 3114ee6f949c39af7850e107f0e615ab ] || { echo "ABORT: train.jsonl md5"; exit 2; }
[ -e $T/data/train.jsonl ] || cp $U/data/train.jsonl $T/data/train.jsonl
S=$(sha1sum < $W/lab27s4/final/adapter_model.safetensors | cut -c1-12); [ "$S" = 28206962e467 ] || { echo "ABORT: adapter $S"; exit 2; }
O=$T/code/measure_t1pub_s4.sh
{ echo '#!/bin/bash'
  echo '# lab27 step 4 on T1pub train (coordinator 12-13 07:0x): copy of measure_t1pub.sh; changed lines: M default, ADAPTER default, SFT_NAME default, arm_method, arm_actor.'
  sed -e '1d' \
      -e 's|^W=/home/wxu/dopt_9b; M=\${M:-\$W/t1pub/meas_cs3};|W=/home/wxu/dopt_9b; M=${M:-$W/t1pub/meas_s4train};|' \
      -e 's|^ADAPTER=\${ADAPTER:-\$W/run3/final}|ADAPTER=${ADAPTER:-$W/lab27s4/final}|' \
      -e 's|SFT_NAME=\${SFT_NAME:-sft9b_r3}|SFT_NAME=${SFT_NAME:-lab27s4}|' \
      -e 's|^arm_method() { \[ \$1 = sft \] \&\& echo cs3_qwen35_9b |arm_method() { [ $1 = sft ] \&\& echo lab27s4_qwen35_9b |' \
      -e 's|echo "Qwen/Qwen3.5-9B@c2022362+run3-adapter@\$ASHA"|echo "Qwen/Qwen3.5-9B@c2022362+lab27-step4-adapter@$ASHA"|' \
      -e 's|--out \$M/state/\$F.check.json > \$M/logs/\$F.check.log 2>&1; then|--out $M/state/$F.check.json > $M/logs/$F.check.log 2>\&1 \|\| $HPY /home/wxu/dopt_9b/t1pub/code/nan_ok.py $M/state/$F.check.json 2>> $M/logs/$F.check.log; then|' $T/code/measure_t1pub.sh
} > $O.tmp
n=$(diff <(sed 1d $T/code/measure_t1pub.sh) <(sed 1,2d $O.tmp) | grep -c '^>' || true)
[ "$n" -eq 6 ] || { echo "ABORT: $n changed lines, expected 6"; diff <(sed 1d $T/code/measure_t1pub.sh) <(sed 1,2d $O.tmp); exit 3; }
mv $O.tmp $O; chmod +x $O
diff <(sed 1d $T/code/measure_t1pub.sh) <(sed 1,2d $O) || true
cp $U/eval_s4_t1pub_train.sh $U/check_t1pub_train.sh $U/nan_ok.py $T/code/; cp $U/readout_t1pub.py $T/code/readout_t1pub_s4.py
cd $T && md5sum code/measure_t1pub_s4.sh code/eval_s4_t1pub_train.sh code/check_t1pub_train.sh code/nan_ok.py data/train.jsonl repo/dopt/families/t1pub_analog/env.py repo/dopt/families/__init__.py stack/agfeas/agfeas_eval.py stack/agfeas/obj/sor.py > code/MD5SUMS_s4train && cat code/MD5SUMS_s4train

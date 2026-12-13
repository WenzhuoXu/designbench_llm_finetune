#!/bin/bash
# lab27 step-4 model on T4 v4.2 held-out (coordinator 12-13 05:08), paired with cs3's j3522: same harness copy (t4r2/repo),
# problems (t4r2/data/heldout_prelim.jsonl), seeds 0-2, B 40, measurement settings. New files only.
#  adapter: lab27/step4/work/run/final (sha1 28206962e467, LoRA on base Qwen3.5-9B @ c2022362, alpha 32) from its Drive
#           copy (gdrive:dopt_backup/orchard/home/lab27s4/keep/final) into /home/wxu/dopt_9b/lab27s4/final.
#  measure_t4r2_s4.sh = measure_t4r2.sh with: M default t4r2/meas_s4, ADAPTER default lab27s4/final, served name lab27s4,
#           method lab27s4_qwen35_9b, actor id ...+lab27-step4-adapter@sha1.
set -euo pipefail
W=/home/wxu/dopt_9b; T=$W/t4r2; A=$W/lab27s4/final
if [ ! -s $A/adapter_model.safetensors ]; then
  mkdir -p $W/lab27s4; rclone copy gdrive:dopt_backup/orchard/home/lab27s4/keep/final $A.tmp --contimeout 20s --timeout 300s --retries 5
  mv $A.tmp $A
fi
S=$(sha1sum < $A/adapter_model.safetensors | cut -c1-12); [ "$S" = 28206962e467 ] || { echo "ABORT: adapter sha1 $S"; exit 2; }
echo "adapter sha1 $S; $(python3 -c "import json; c=json.load(open('$A/adapter_config.json')); print('r', c.get('r'), 'alpha', c.get('lora_alpha'), 'base', c.get('base_model_name_or_path')[-60:])")"
cd $T/code_s4 && sed -i 's/\r$//' *.sh
O=$T/code/measure_t4r2_s4.sh
{ echo '#!/bin/bash'
  echo '# lab27 step 4 on T4 v4.2 held-out (coordinator 12-13 05:08): copy of measure_t4r2.sh; changed lines: M default, ADAPTER default, SFT_NAME default, arm_method, arm_actor.'
  sed -e '1d' \
      -e 's|^W=/home/wxu/dopt_9b; M=\${M:-\$W/t4r2/meas_cs3};|W=/home/wxu/dopt_9b; M=${M:-$W/t4r2/meas_s4};|' \
      -e 's|^ADAPTER=\${ADAPTER:-\$W/run3/final}|ADAPTER=${ADAPTER:-$W/lab27s4/final}|' \
      -e 's|SFT_NAME=\${SFT_NAME:-sft9b_r3}|SFT_NAME=${SFT_NAME:-lab27s4}|' \
      -e 's|^arm_method() { \[ \$1 = sft \] \&\& echo cs3_qwen35_9b |arm_method() { [ $1 = sft ] \&\& echo lab27s4_qwen35_9b |' \
      -e 's|echo "Qwen/Qwen3.5-9B@c2022362+run3-adapter@\$ASHA"|echo "Qwen/Qwen3.5-9B@c2022362+lab27-step4-adapter@$ASHA"|' $T/code/measure_t4r2.sh
} > $O.tmp
n=$(diff <(sed 1d $T/code/measure_t4r2.sh) <(sed 1,2d $O.tmp) | grep -c '^>' || true)
[ "$n" -eq 5 ] || { echo "ABORT: $n changed lines, expected 5"; diff <(sed 1d $T/code/measure_t4r2.sh) <(sed 1,2d $O.tmp); exit 3; }
mv $O.tmp $O; chmod +x $O
diff <(sed 1d $T/code/measure_t4r2.sh) <(sed 1,2d $O) || true
cp $T/code_s4/eval_s4_t4r2.sh $T/code/eval_s4_t4r2.sh
cd $T && md5sum code/measure_t4r2_s4.sh code/eval_s4_t4r2.sh data/heldout_prelim.jsonl repo/dopt/families/t4_thermal_r2/env.py repo/dopt/families/__init__.py repo/dopt/cli.py > code/MD5SUMS_s4 && cat code/MD5SUMS_s4

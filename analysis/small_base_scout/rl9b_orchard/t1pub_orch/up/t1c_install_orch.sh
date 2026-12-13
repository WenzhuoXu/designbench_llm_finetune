#!/bin/bash
# T1pub collection on Orchard, install (login node): pull Orchard's inputs from Drive (t1c_xfer: pool2, states_orch.jsonl,
# states_t1pub_v3.jsonl, MANIFEST.md5 written by drc's t1c_split_drc.sh), install the driver, write MD5SUMS_t1c, install
# stage 84 behind stage 83 (temp name + mv), write READY. A rerun before stage 84 starts replaces the list (new split);
# once the stage runs, the list is not replaced here.
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; X=$L/t1c; U=$X/up; DS=$W/dopt_sft/stages; D=gdrive:dopt_backup/lab27/t1c_xfer
CL=$W/dopt_sft/logs/chain_185460.out
cd $U && sed -i 's/\r$//' *.sh *.py
[ -e $X/D0CHECK_OK ] || { echo "ABORT: design0 check has not passed (D0CHECK_OK)"; exit 2; }
[ "$(md5sum < $U/lab27_collect_t1c.py | cut -c1-8)" = d126e8b4 ] || { echo "ABORT: lab27_collect_t1c.py md5"; exit 2; }
if grep -q "stage 84_lab27t1c_9b START" $CL 2>/dev/null; then echo "ABORT: stage 84 has started; the list is not replaced here"; exit 1; fi
rm -rf $X/xfer.tmp && mkdir -p $X/xfer.tmp
rclone copy $D $X/xfer.tmp --transfers 8 -q
(cd $X/xfer.tmp && md5sum -c --quiet MANIFEST.md5) || { echo "ABORT: MANIFEST.md5 check failed"; exit 2; }
if [ -e $X/pool2 ]; then
  diff -rq $X/pool2 $X/xfer.tmp/pool2 > /dev/null || { echo "ABORT: pool2 present and different"; exit 2; }
else
  mv $X/xfer.tmp/pool2 $X/pool2
fi
cp $X/xfer.tmp/states_t1pub_v3.jsonl $X/.v3.tmp && mv $X/.v3.tmp $X/states_t1pub_v3.jsonl
cp $U/lab27_collect_t1c.py $X/.lc.tmp && mv $X/.lc.tmp $X/lab27_collect_t1c.py
cp $X/xfer.tmp/states_orch.jsonl $X/.orch.tmp && mv $X/.orch.tmp $X/states_orch.jsonl
cp $U/lab27_chain_t1c.sh $X/.chain.tmp && mv $X/.chain.tmp $X/lab27_chain_t1c.sh
bash -n $X/lab27_chain_t1c.sh && bash -n $U/84_lab27t1c_9b.sh
(cd $X && md5sum lab27_chain_t1c.sh states_orch.jsonl lab27_collect_t1c.py ../r5/r5_merge.sh up/t1c_d0_ok.py data/train.jsonl \
   harness_t1c/dopt/families/__init__.py harness_t1c/dopt/families/t1pub_analog/env.py harness_t1c/dopt/episode.py \
   harness_t1c/dopt/context.py harness_t1c/dopt/llm.py stack/agfeas/agfeas_eval.py stack/agfeas/obj/sor.py \
   stack/ngspice_trace/ngspice.sh stack/ngspice_trace/ngspice > .MD5SUMS_t1c.new && mv .MD5SUMS_t1c.new MD5SUMS_t1c \
   && md5sum -c --quiet MD5SUMS_t1c && echo t1c_md5ok)
if [ ! -e $DS/84_lab27t1c_9b.sh ]; then
  cp $U/84_lab27t1c_9b.sh $DS/.84_lab27t1c_9b.tmp && chmod +x $DS/.84_lab27t1c_9b.tmp && mv $DS/.84_lab27t1c_9b.tmp $DS/84_lab27t1c_9b.sh
  cp $U/84_lab27t1c_9b.sh $X/84_lab27t1c_9b.sh.installed
  echo "installed 84_lab27t1c_9b.sh $(date '+%F %T') md5 $(md5sum < $DS/84_lab27t1c_9b.sh | cut -c1-8)"
fi
touch $X/READY
rm -rf $X/xfer.tmp
echo "states_orch.jsonl: $(wc -l < $X/states_orch.jsonl) states (orders $(head -c 400 $X/states_orch.jsonl | grep -o '"order": [0-9]*' | head -1) ..); pool2 $(ls $X/pool2/episodes | wc -l) episodes; READY"
ls -la $DS | tail -4

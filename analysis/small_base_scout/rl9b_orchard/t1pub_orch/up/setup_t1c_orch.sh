#!/bin/bash
# T1pub collection on Orchard (coordinator 12-13 10:3x): solver stack, harness copy and design0 check. New files under
# dopt_b1_9b/lab27/t1c only; nothing a running stage reads is touched.
#  stack = drc's t1pub_stack.tgz (5ccd3b08; trace's solver of record, MD5SUMS_stack, 3,201 files): agfeas_eval.py + obj/sor.py,
#          the AnalogGym sky130 model tree, the AnalogGym Amplifier benches, trace's ngspice 44.2 binary and its libraries.
#          Path edits as on drc (AG, WORK, NG in agfeas_eval.py; W in sor.py); NG = stack/ngspice_trace/ngspice.sh.
#  harness_t1c = cp -a r5/harness_r5 (55159df + t4_thermal_r2 + t2pub_airfoil; every file the collection imports equals drc's
#          t1pub/repo) + dopt/families/t1pub_analog (env.py 994a1c73) + the registry with T1pub_analog / alias T1pub.
#  data/train.jsonl = the T1pub train file of 09:42 (09e6aa46), the file drc scores with.
#  check (run_d0check.sh, background, login node): every train record's design0 re-solved against its reading0.
set -euo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; X=$L/t1c; U=$X/up; S=$X/stack; H5=$L/r5/harness_r5; H=$X/harness_t1c
cd $U && sed -i 's/\r$//' *.sh *.py t1pub_analog/*.py
[ "$(md5sum < $U/t1pub_stack.tgz | cut -c1-8)" = 5ccd3b08 ] || { echo "ABORT: stack tarball md5"; exit 2; }
[ "$(md5sum < $U/t1pub_analog/env.py | cut -c1-8)" = 994a1c73 ] || { echo "ABORT: t1pub_analog env.py md5"; exit 2; }
[ "$(md5sum < $U/train.jsonl | cut -c1-8)" = 09e6aa46 ] || { echo "ABORT: train.jsonl md5"; exit 2; }
mkdir -p $X/data $X/logs $X/tmp/agf
cp $U/train.jsonl $X/data/train.jsonl
if [ ! -e $S ]; then
  rm -rf $X/stack.tmp && mkdir -p $X/stack.tmp && tar xzf $U/t1pub_stack.tgz -C $X/stack.tmp
  (cd $X/stack.tmp/stack && md5sum -c --quiet ../MD5SUMS_stack) || { echo "ABORT: MD5SUMS_stack"; exit 2; }
  cp $X/stack.tmp/MD5SUMS_stack $X/MD5SUMS_stack
  A=$X/stack.tmp/stack/agfeas/agfeas_eval.py; R=$X/stack.tmp/stack/agfeas/obj/sor.py
  cp -p $A $A.orig; cp -p $R $R.orig
  sed -e "s|^AG = \"/trace/home/wxu2/dopt/data/src/AnalogGym/AnalogGym/Amplifier\"\$|AG = \"$S/AnalogGym/Amplifier\"   # Orchard copy of trace path|" \
      -e "s|^WORK = \"/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211\"\$|WORK = \"$S/agfeas\"   # Orchard copy of trace path|" \
      -e "s|^NG = \"/trace/home/wxu2/dopt/envs/ngspice/bin/ngspice\"\$|NG = \"$S/ngspice_trace/ngspice.sh\"   # trace binary under trace glibc/libm|" $A.orig > $A
  sed -e "s|^W = \"/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211\"\$|W = \"$S/agfeas\"   # Orchard copy of trace path|" $R.orig > $R
  n1=$(diff $A.orig $A | grep -c '^>' || true); n2=$(diff $R.orig $R | grep -c '^>' || true)
  [ "$n1" -eq 3 ] && [ "$n2" -eq 1 ] || { echo "ABORT: path edits $n1/$n2 (3/1 expected)"; exit 3; }
  grep -n '/trace' $A $R && { echo "ABORT: trace path left"; exit 3; } || true
  cp $U/ngspice.sh $X/stack.tmp/stack/ngspice_trace/ngspice.sh; chmod +x $X/stack.tmp/stack/ngspice_trace/ngspice.sh
  mv $X/stack.tmp/stack $S && rm -rf $X/stack.tmp
fi
$S/ngspice_trace/ngspice.sh -v 2>&1 | head -2
if [ ! -e $H ]; then
  [ "$(cat $H5/COMMIT)" = 55159df ] && [ "$(md5sum < $H5/dopt/families/__init__.py | cut -c1-8)" = 064d226e ] \
    || { echo "ABORT: harness_r5 COMMIT / registry md5"; exit 2; }
  rm -rf $H.tmp && cp -a $H5 $H.tmp && find $H.tmp -name __pycache__ -type d -prune -exec rm -rf {} +
  mkdir -p $H.tmp/dopt/families/t1pub_analog
  cp $U/t1pub_analog/env.py $U/t1pub_analog/__init__.py $H.tmp/dopt/families/t1pub_analog/
  cp $U/families_init_t1c.py $H.tmp/dopt/families/__init__.py
  diff <(sed 's/, "T1pub": "T1pub_analog"//' $H.tmp/dopt/families/__init__.py | grep -v 'T1pub_analog\|AnalogGym amplifiers as published') \
       $H5/dopt/families/__init__.py > /dev/null || { echo "ABORT: registry differs from harness_r5's beyond the T1pub lines"; exit 2; }
  mv $H.tmp $H
fi
cd $X && md5sum harness_t1c/dopt/families/__init__.py harness_t1c/dopt/families/t1pub_analog/*.py harness_t1c/dopt/episode.py \
  harness_t1c/dopt/context.py harness_t1c/dopt/llm.py harness_t1c/dopt/replay.py stack/agfeas/agfeas_eval.py stack/agfeas/obj/sor.py \
  stack/ngspice_trace/ngspice.sh stack/ngspice_trace/ngspice data/train.jsonl

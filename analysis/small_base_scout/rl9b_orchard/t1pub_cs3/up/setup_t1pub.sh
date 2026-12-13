#!/bin/bash
# T1pub on drc (coordinator 12-13 03:08): harness copy and solver stack. New files only.
#  repo  = cp -a of t2pub/repo (repo_meas 55159df + t2pub_airfoil + unscored save + solver_check TIMING cpu_s) + t1pub_analog
#          (family-builder a4b05c7, env.py 994a1c73) + registry T1pub_analog / alias T1pub.
#  stack = trace's solver of record, copied (MD5SUMS_stack, 3,201 files): agfeas_eval.py + obj/sor.py, the AnalogGym
#          repository's sky130 model tree (mosfet_model/sky130_pdk), AnalogGym Amplifier benches, trace's ngspice binary and
#          libraries; in the two python files only the trace paths change (AG, WORK, NG in agfeas_eval.py; W in sor.py);
#          NG = stack/ngspice_trace/ngspice.sh (the trace binary under trace's glibc/libm). DOPT_AGFEAS points the module there.
set -euo pipefail
W=/home/wxu/dopt_9b; T=$W/t1pub; S=$T/stack; U=$T/up
cd $U && sed -i 's/\r$//' *.sh *.py t1pub_analog/*.py
[ "$(md5sum < t1pub_analog/env.py | cut -c1-8)" = 994a1c73 ] || { echo "ABORT: t1pub_analog env.py md5"; exit 2; }
# solver stack path edits (originals kept as .orig)
A=$S/agfeas/agfeas_eval.py; R=$S/agfeas/obj/sor.py
[ -e $A.orig ] || cp -p $A $A.orig; [ -e $R.orig ] || cp -p $R $R.orig
sed -e 's|^AG = "/trace/home/wxu2/dopt/data/src/AnalogGym/AnalogGym/Amplifier"$|AG = "/home/wxu/dopt_9b/t1pub/stack/AnalogGym/Amplifier"   # drc copy of trace path|' \
    -e 's|^WORK = "/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211"$|WORK = "/home/wxu/dopt_9b/t1pub/stack/agfeas"   # drc copy of trace path|' \
    -e 's|^NG = "/trace/home/wxu2/dopt/envs/ngspice/bin/ngspice"$|NG = "/home/wxu/dopt_9b/t1pub/stack/ngspice_trace/ngspice.sh"   # trace binary under trace glibc/libm|' $A.orig > $A
sed -e 's|^W = "/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211"$|W = "/home/wxu/dopt_9b/t1pub/stack/agfeas"   # drc copy of trace path|' $R.orig > $R
n1=$(diff $A.orig $A | grep -c '^>' || true); n2=$(diff $R.orig $R | grep -c '^>' || true)
[ "$n1" -eq 3 ] && [ "$n2" -eq 1 ] || { echo "ABORT: path edits $n1/$n2 (3/1 expected)"; exit 3; }
grep -n '/trace' $A $R && { echo "ABORT: trace path left"; exit 3; } || true
cp $U/ngspice.sh $S/ngspice_trace/ngspice.sh; chmod +x $S/ngspice_trace/ngspice.sh
$S/ngspice_trace/ngspice.sh -v 2>&1 | head -2
# harness copy
if [ ! -e $T/repo ]; then
  cp -a $W/t2pub/repo $T/repo.tmp
  mkdir -p $T/repo.tmp/dopt/families/t1pub_analog
  cp $U/t1pub_analog/env.py $U/t1pub_analog/__init__.py $T/repo.tmp/dopt/families/t1pub_analog/
  [ "$(md5sum < $T/repo.tmp/dopt/families/__init__.py | cut -c1-8)" = ad909b5e ] || { echo "ABORT: t2pub registry md5"; exit 2; }
  cp $U/families_init.py $T/repo.tmp/dopt/families/__init__.py
  mv $T/repo.tmp $T/repo
fi
mkdir -p $T/data $T/code $T/logs $T/tmp/agf
cp $S/heldout.jsonl $T/data/heldout.jsonl
cd $T && md5sum repo/dopt/families/__init__.py repo/dopt/families/t1pub_analog/*.py repo/dopt/cli.py repo/dopt/solver_check.py \
  stack/agfeas/agfeas_eval.py stack/agfeas/obj/sor.py stack/ngspice_trace/ngspice.sh stack/ngspice_trace/ngspice data/heldout.jsonl
sha256sum data/heldout.jsonl | cut -c1-16

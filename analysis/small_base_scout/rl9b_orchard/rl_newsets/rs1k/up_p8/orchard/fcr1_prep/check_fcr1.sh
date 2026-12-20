#!/bin/bash
# fcr1 build check: unpack impl_fcr1 under a temp name, strip CR, md5 check, imports on both sides. Never touches a live file.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/fcr1_prep; T=$R9/.impl_fcr1.tmp
rm -rf $T && mkdir -p $T && tar -xzf $X/up/impl_fcr1.tgz -C $T --strip-components=1 || exit 2
find $T -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.json' -o -name MD5SUMS \) -exec sed -i 's/\r$//' {} +
(cd $T && md5sum -c --quiet MD5SUMS) && echo "md5 ok" || { echo "MD5 FAIL"; exit 3; }
export DOPT_T1P_QTABLE=$T/configs/q_table_fcr1.json DOPT_EXR1_STABLE=$T/configs/s_table_exr1.json
FPY=$W/dopt/solvers/bin/python_pinned; HARN=$R9/harness_rs1; KIT=$R9/t4d1_prep/kit; SITE=$R9/t4d1_prep/site
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  PYTHONNOUSERSITE=1 PYTHONPATH=$SITE:$KIT:$HARN:$T $FPY $X/check_fcr1.py harness ) 2>&1 | tail -5
PYTHONPATH=$HARN:$T timeout 900 $W/envs/verl/bin/python $X/check_fcr1.py trainer 2>&1 | grep -v Warning | tail -60

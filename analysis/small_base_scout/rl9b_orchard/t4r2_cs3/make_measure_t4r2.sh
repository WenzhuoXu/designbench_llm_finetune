#!/bin/bash
# Builds t4r2/code/measure_t4r2.sh from code_r3/dopt9b_measure_r3.sh (only read): harness = t4r2/repo, output default
# t4r2/meas_cs3, family default T4, table step off (dopt.rescore needs the better witness; search jobs 787016-18).
set -euo pipefail
W=/home/wxu/dopt_9b; T=$W/t4r2; S=$W/code_r3/dopt9b_measure_r3.sh; O=$T/code/measure_t4r2.sh
{
  echo '#!/bin/bash'
  echo '# T4 v4.2 (coordinator 12-13): copy of code_r3/dopt9b_measure_r3.sh; changed lines: H, M default, FAMS default, table step.'
  sed -e '1d' \
      -e 's|^H=\$W/repo_meas |H=$W/t4r2/repo |' \
      -e 's|^W=/home/wxu/dopt_9b; M=\${M:-\$W/meas_r3};|W=/home/wxu/dopt_9b; M=${M:-$W/t4r2/meas_cs3};|' \
      -e 's|^FAMS=\${FAMS:-"T4 T3 T1 T2"}|FAMS=${FAMS:-"T4"}|' \
      -e 's|^  tables s\$NS$|  : table step off until the better witness exists|' "$S"
} > $O.tmp
n=$(diff <(sed 1d "$S") <(sed 1,2d $O.tmp) | grep -c '^>' || true)
[ "$n" -eq 4 ] || { echo "ABORT: $n changed lines, expected 4"; exit 3; }
mv $O.tmp $O; chmod +x $O
diff <(sed 1d "$S") <(sed 1,2d $O) || true

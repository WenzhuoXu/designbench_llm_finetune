#!/bin/bash
# Builds t2pub/code/measure_t2pub.sh from code_r3/dopt9b_measure_r3.sh (the stored cs3 measurement script, only read):
# harness = t2pub/repo, output default t2pub/meas_cs3, family default T2pub, table step off (dopt.rescore needs the
# better witness, which the label runs 787019-21 have not written yet; episodes are stored and scored later).
set -euo pipefail
W=/home/wxu/dopt_9b; T=$W/t2pub; S=$W/code_r3/dopt9b_measure_r3.sh; O=$T/code/measure_t2pub.sh
{
  echo '#!/bin/bash'
  echo '# T2pub (coordinator 12-12 late): copy of code_r3/dopt9b_measure_r3.sh; changed lines: H, M default, FAMS default, table step.'
  sed -e '1d' \
      -e 's|^H=\$W/repo_meas |H=$W/t2pub/repo |' \
      -e 's|^W=/home/wxu/dopt_9b; M=\${M:-\$W/meas_r3};|W=/home/wxu/dopt_9b; M=${M:-$W/t2pub/meas_cs3};|' \
      -e 's|^FAMS=\${FAMS:-"T4 T3 T1 T2"}|FAMS=${FAMS:-"T2pub"}|' \
      -e 's|^  tables s\$NS$|  : table step off until the better witness exists|' "$S"
} > $O.tmp
n=$(diff <(sed 1d "$S") <(sed 1,2d $O.tmp) | grep -c '^>' || true)
[ "$n" -eq 4 ] || { echo "ABORT: $n changed lines, expected 4"; diff <(sed 1d "$S") <(sed 1,2d $O.tmp); exit 3; }
mv $O.tmp $O; chmod +x $O
diff <(sed 1d "$S") <(sed 1,2d $O) || true

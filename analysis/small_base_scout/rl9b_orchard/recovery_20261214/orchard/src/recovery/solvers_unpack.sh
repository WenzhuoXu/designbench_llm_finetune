#!/bin/bash
# Recovery 12-14, solver bundle: unpack trace's build v1 (12-03) + the glibc add-on at /project/community/wxu2/dopt/solvers,
# setup.sh (conda-unpack, spinit prefix), then the pinned-numerics files as on drc (env_pinned.sh, bin/python_pinned).
set -uo pipefail
W=/project/community/wxu2; DL=$W/dopt/bundle_dl; B=$W/dopt/solvers; HS=$HOME/dopt_stack
log() { echo "=== $(date '+%F %T') [solvers] $*" | tee -a $HS/RECOVERY_LOG.txt; }
[ -e $B/.unpacked ] && { log "$B already unpacked"; exit 0; }
[ -e $B ] && { log "ABORT: $B exists without .unpacked"; exit 4; }
log "unpack start on $(hostname -s)"
rm -rf $B.tmp && mkdir -p $B.tmp
tar xzf $DL/dopt_solvers_v1/dopt_solvers_v1.tar.gz -C $B.tmp || { log "ABORT: main tar"; exit 4; }
tar xzf $DL/dopt_solvers_v1_glibc/dopt_solvers_v1_glibc.tar.gz -C $B.tmp || { log "ABORT: glibc tar"; exit 4; }
mv $B.tmp $B
bash $B/setup.sh > $HS/solvers_setup.out 2>&1 || { log "ABORT: setup.sh ($(tail -2 $HS/solvers_setup.out | tr '\n' ' '))"; exit 4; }
cp $HS/src/recovery/env_pinned.sh $B/env_pinned.sh
cp $HS/src/recovery/python_pinned $B/bin/python_pinned; chmod 755 $B/bin/python_pinned
( source $B/env.sh; source $B/env_pinned.sh
  echo "DOPT_PY=$DOPT_PY"; $DOPT_PY -c 'import sys, numpy, scipy; print(sys.version.split()[0], numpy.__version__, scipy.__version__)'
  $DOPT_NGSPICE -v 2>&1 | head -3 ) > $HS/solvers_check.out 2>&1
log "unpacked: $(du -sh $B | cut -f1), $(find $B -type f | wc -l) files; md5 env_pinned.sh $(md5sum < $B/env_pinned.sh | cut -c1-8) python_pinned $(md5sum < $B/bin/python_pinned | cut -c1-8) env.sh $(md5sum < $B/env.sh | cut -c1-8); check: $(tr '\n' ' ' < $HS/solvers_check.out | cut -c1-300)"

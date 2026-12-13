#!/bin/sh
# T1pub solver of record on Orchard (as drc's t1pub/stack/ngspice_trace/ngspice.sh): trace's ngspice 44.2 binary itself
# (md5 28ec22e5) with trace's libstdc++ / libgomp / libgcc_s (stack/tracelib) under trace's glibc 2.28 and libm (the solver
# bundle's glibc directory; ld-linux, libc, libm have the same md5 on Orchard and drc); the ngspice share directory is the
# bundle's (spinit differs from drc's only in the site paths of its code models, which are identical files).
B=/project/community/wxu2/dopt/solvers; S=/project/community/wxu2/dopt_b1_9b/lab27/t1c/stack
SPICE_LIB_DIR="$B/ngspice/share/ngspice" SPICE_SCRIPTS="$B/ngspice/share/ngspice/scripts" \
  exec "$B/glibc/ld-linux-x86-64.so.2" --library-path "$B/glibc:$S/tracelib" "$S/ngspice_trace/ngspice" "$@"

#!/bin/sh
# T1pub solver of record on drc: trace's ngspice 44.2 binary itself (trace:/trace/scratch/biosimmlab/wxu2/dopt/envs/ngspice/
# bin/ngspice, md5 28ec22e5, the NG of agfeas_eval.py) with trace's libstdc++ / libgomp / libgcc_s (envs/dopt/lib, its RPATH)
# under trace's glibc 2.28 and libm (the solver bundle's glibc directory, built on trace for bitwise answers on drc); the
# ngspice share directory (spinit, code models) is the bundle's copy of trace's.
B=/storage/wxu/dopt/solvers; S=/home/wxu/dopt_9b/t1pub/stack
SPICE_LIB_DIR="$B/ngspice/share/ngspice" SPICE_SCRIPTS="$B/ngspice/share/ngspice/scripts" \
  exec "$B/glibc/ld-linux-x86-64.so.2" --library-path "$B/glibc:$S/tracelib" "$S/ngspice_trace/ngspice" "$@"

#!/bin/bash
# NGSPICE_BIN wrapper: appends one line per simulator call to $NGSPICE_CALL_LOG, then runs the env's ngspice unchanged.
echo "$(date +%s.%N) cwd=$PWD args=$*" >> "${NGSPICE_CALL_LOG:-/dev/null}"
exec "${NGSPICE_REAL:-/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/slic/bin/ngspice}" "$@"

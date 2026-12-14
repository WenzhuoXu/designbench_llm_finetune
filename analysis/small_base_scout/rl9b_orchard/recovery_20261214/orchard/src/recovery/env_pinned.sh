# source AFTER env.sh (see slurm/dopt_bundle_pin.sh): numerics identical to trace (AMD EPYC 7713, glibc 2.28)
_B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export DOPT_PY=$_B/bin/python_pinned DOPT_PYTHON=$_B/bin/python_pinned
export NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
export OPENBLAS_CORETYPE=ZEN OPENBLAS_NUM_THREADS=1
export DOPT_NUMERICS="pinned: glibc 2.28 libm, numpy X86_V3, OpenBLAS Zen, 1 thread"
unset _B

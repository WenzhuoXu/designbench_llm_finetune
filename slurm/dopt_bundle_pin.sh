#!/bin/bash
# Machine-independent numerics for the dopt solver bundle (12-04, T2 replay on drc). Installs into a bundle root:
#   bin/python_pinned  the bundle's Python run through the bundle's glibc 2.28 loader and libraries (trace's libm)
#   env_pinned.sh      source AFTER env.sh: DOPT_PY -> python_pinned; numpy SIMD dispatch held at X86_V3 (AVX2,
#                      trace's level); OpenBLAS held at its Zen kernels (trace's); one BLAS thread
# Why: the T2 env's CST geometry (Bernstein basis x**i, B @ coefficients, the camber least-squares behind
# SET_CAMBER) ran through CPU-dispatched code: numpy's AVX-512 power kernels, OpenBLAS's SapphireRapids kernels and
# the host glibc 2.35 libm on drc, against AVX2, Zen kernels and glibc 2.28 on trace. The designs then differed in the
# last bits (design keys differ; XFOIL readings were the same). With these pins drc reproduces trace bitwise; on trace
# the same settings change nothing. env.sh itself is left as it is (running jobs source it); new jobs opt in:
#   export DOPT_CODE=<checkout>; source <bundle>/env.sh; source <bundle>/env_pinned.sh; export PYTHONPATH=<checkout>
# Usage: bash slurm/dopt_bundle_pin.sh <bundle root>     (idempotent; temp file + mv)
set -euo pipefail
B=$(cd "${1:?bundle root}" && pwd -P)
[ -x "$B/glibc/ld-linux-x86-64.so.2" ] && [ -x "$B/py/bin/python" ] || { echo "ABORT: $B lacks glibc/ or py/"; exit 2; }
cat > "$B/bin/.python_pinned.tmp" <<'EOF'
#!/bin/sh
# the bundle's Python on the bundle's glibc 2.28 (trace's libm); see env_pinned.sh
B=$(cd "$(dirname "$0")/.." && pwd -P)
exec "$B/glibc/ld-linux-x86-64.so.2" --library-path "$B/glibc:$B/py/lib" "$B/py/bin/python" "$@"
EOF
chmod +x "$B/bin/.python_pinned.tmp" && mv "$B/bin/.python_pinned.tmp" "$B/bin/python_pinned"
cat > "$B/.env_pinned.tmp" <<'EOF'
# source AFTER env.sh (see slurm/dopt_bundle_pin.sh): numerics identical to trace (AMD EPYC 7713, glibc 2.28)
_B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export DOPT_PY=$_B/bin/python_pinned DOPT_PYTHON=$_B/bin/python_pinned
export NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
export OPENBLAS_CORETYPE=ZEN OPENBLAS_NUM_THREADS=1
export DOPT_NUMERICS="pinned: glibc 2.28 libm, numpy X86_V3, OpenBLAS Zen, 1 thread"
unset _B
EOF
mv "$B/.env_pinned.tmp" "$B/env_pinned.sh"
echo "installed $B/bin/python_pinned and $B/env_pinned.sh"

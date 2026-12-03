#!/bin/bash
# Overlay for the dopt solver bundle: trace's glibc 2.28 (loader, libc, libm, ...) and wrappers that
# run ngspice and XFOIL through that loader, so their libm calls give trace's results on any host
# (drc glibc 2.35 made one AnalogGym transient abort with "timestep too small" where trace's ran).
#   bash slurm/dopt_bundle_glibc.sh TAG       -> $S/bundle/dopt_solvers_TAG_glibc/dopt_solvers_TAG_glibc.tar.gz
# Install: tar -xzf ... -C <bundle root> (overwrites bin/ngspice and xfoil/bin/xfoil with wrappers).
set -euo pipefail
TAG=${1:?tag}
S=/trace/scratch/biosimmlab/wxu2/dopt
ST=$S/bundle/glibc_stage_$TAG
OUT=$S/bundle/dopt_solvers_${TAG}_glibc
rm -rf $ST $OUT; mkdir -p $ST/glibc $ST/bin $ST/xfoil/bin $OUT
for l in ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libmvec.so.1 libdl.so.2 libpthread.so.0 librt.so.1 libnss_files.so.2 libutil.so.1; do
  cp -L /lib64/$l $ST/glibc/$l
done
cp -a $S/bundle/build_$TAG/stage/xfoil/bin/xfoil $ST/xfoil/bin/xfoil.real
cat > $ST/bin/ngspice <<'EOF'
#!/bin/sh
# ngspice 44.2 under the bundle's glibc 2.28 (trace's libm)
B=$(cd "$(dirname "$0")/.." && pwd -P)
SPICE_LIB_DIR="$B/ngspice/share/ngspice" SPICE_SCRIPTS="$B/ngspice/share/ngspice/scripts" \
  exec "$B/glibc/ld-linux-x86-64.so.2" --library-path "$B/glibc:$B/py/lib" "$B/ngspice/bin/ngspice" "$@"
EOF
cat > $ST/xfoil/bin/xfoil <<'EOF'
#!/bin/sh
# XFOIL 6.99 under the bundle's glibc 2.28 (trace's libm)
B=$(cd "$(dirname "$0")/../.." && pwd -P)
exec "$B/glibc/ld-linux-x86-64.so.2" --library-path "$B/glibc:$B/py/lib" "$B/xfoil/bin/xfoil.real" "$@"
EOF
chmod +x $ST/bin/ngspice $ST/xfoil/bin/xfoil
rpm -q glibc > $ST/glibc/VERSION || true
tar -C $ST -czf $OUT/dopt_solvers_${TAG}_glibc.tar.gz .
(cd $OUT && sha256sum dopt_solvers_${TAG}_glibc.tar.gz > SHA256SUMS)
ls -la $OUT

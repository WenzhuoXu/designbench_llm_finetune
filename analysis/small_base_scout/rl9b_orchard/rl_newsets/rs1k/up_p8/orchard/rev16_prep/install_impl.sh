#!/bin/bash
# install_impl.sh SRC DEST: DEST = impl_mpr1c (copied whole) + rev16's new modules, config and launcher; MD5SUMS over every file.
set -euo pipefail
R9=/project/community/wxu2/dopt_b1_9b; SRC=$1; D=$2; T=$D.tmp$$
[ ! -e $D ] || { echo "$D exists"; exit 1; }
(cd $R9/impl_mpr1c && md5sum -c --quiet MD5SUMS)
cp -r $R9/impl_mpr1c $T; find $T -name __pycache__ -type d -prune -exec rm -rf {} +; rm -f $T/MD5SUMS
for f in $(cd $SRC && find . -type f ! -name '.*'); do
  [ ! -e $T/$f ] || { echo "$f would replace a file of impl_mpr1c"; exit 1; }
  ! grep -q $'\r' $SRC/$f || { echo "$f holds CR"; exit 1; }
  cp $SRC/$f $T/$f
done
chmod +x $T/scripts/*.sh
(cd $T && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
mv $T $D; md5sum $D/MD5SUMS

#!/bin/bash
# Recovery 12-14, solver bundle: download from Drive (trace's build v1 of 12-03 + glibc add-on), sha256 check, list layout.
set -uo pipefail
W=/project/community/wxu2; DL=$W/dopt/bundle_dl; G=gdrive:dopt_backup/trace/scratch/dopt/bundle
mkdir -p $DL
/usr/bin/rclone copy $G $DL --transfers 4 -q || { echo "pull failed"; exit 4; }
(cd $DL/dopt_solvers_v1 && cat SHA256SUMS && sha256sum -c SHA256SUMS) || exit 4
(cd $DL/dopt_solvers_v1_glibc && cat SHA256SUMS && sha256sum -c SHA256SUMS) || exit 4
echo "## main tar top"; tar tzf $DL/dopt_solvers_v1/dopt_solvers_v1.tar.gz | awk -F/ '{print $1"/"$2}' | sort -u | head -30
echo "## glibc tar"; tar tzf $DL/dopt_solvers_v1_glibc/dopt_solvers_v1_glibc.tar.gz | head -30
ls -la $DL/*

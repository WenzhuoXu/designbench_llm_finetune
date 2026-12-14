#!/bin/bash
# Recovery 12-14: dopt_sft/code from the 12-13 code tarball (tar could not extract through the dopt_sft symlink:
# "Invalid cross-device link"). Extract the directory under $HOME/dopt_stack/tar_code_dir, copy into dopt_sft/code,
# mark the code tar done, move stage 93r's failed marker aside so the chain runs it again.
set -uo pipefail
W=/project/community/wxu2; HS=$HOME/dopt_stack; D=$HS/dopt_sft; G=gdrive:dopt_backup
log() { echo "=== $(date '+%F %T') [fix code dir] $*" | tee -a $HS/RECOVERY_LOG.txt; }
mkdir -p $HS/tar_code_dir $D/code
/usr/bin/rclone cat $G/orchard/project/dopt_b1_9b/wipe_20261213/code_adapters_20261213.tar | tar -x -C $HS/tar_code_dir dopt_sft/code 2> $HS/tar_code_dir.err
[ -s $HS/tar_code_dir/dopt_sft/code/usr1_boundary.sh ] || { log "ABORT: extraction ($(tail -2 $HS/tar_code_dir.err | tr '\n' ' '))"; exit 4; }
cp -n -p $HS/tar_code_dir/dopt_sft/code/* $D/code/
[ "$(md5sum < $D/code/usr1_boundary.sh | cut -c1-8)" = 4ca57023 ] || { log "ABORT: usr1_boundary.sh md5"; exit 4; }
cmp $D/code/usr1_boundary.sh $HS/src/chain_boundary_20261212/usr1_boundary.sh || { log "ABORT: differs from git"; exit 4; }
touch $HS/markers/tar_code
log "dopt_sft/code: $(cd $D/code && md5sum * | awk '{print substr($1,1,8), $2}' | tr '\n' ' ')(usr1_boundary.sh equal to git)"
[ -e $D/stages/93r_restore_9b.failed ] && mv $D/stages/93r_restore_9b.failed $D/logs/93r_restore_9b.failed.$(date +%H%M) && log "stage 93r failed marker moved to logs/ (rerun by the chain)"

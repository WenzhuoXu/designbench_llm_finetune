#!/bin/bash
# 9B line (2026-12-05): installs the 9B B1 files on a login node, into their own directory. Copies only; nothing runs.
#   bash deploy_9b.sh orchard <src dir>     -> /project/community/wxu2/dopt_b1_9b/{impl,harness,scripts}
#   bash deploy_9b.sh trace   <src dir>     -> /trace/scratch/biosimmlab/wxu2/dopt/code/b1_9b/{impl,harness,scripts}
# <src dir> holds what was uploaded from branch claude/upbeat-bassi-bb4a89:
#   overlay/  (dopt_rl/{agent_loop,losses,trainer}.py, configs/{b1_9b,agent_loops_9b}.yaml, configs/adv_scale_seed_27b.json,
#              scripts/{b1_stage_9b,ckpt_backup_loop}.sh; an existing impl is updated with update_overlay_9b.sh)
#   scripts/  (merge_sft_adapter.py, trainpool_9b_orchard.sh, build_pool_9b_trace.sh, deploy_9b.sh)
#   harness_55159df.tar  (git archive 55159df dopt: the harness of every 9B episode, = drc repo_meas)
#   impl_base/  (trace only: the Orchard dopt_b1/impl files, md5-checked below)
# The Orchard source impl is /project/community/wxu2/dopt_b1/impl. The running 27B job reads it; it is read here, never written.
# An existing destination impl or harness is left as it is: a running 9B job may read it.
set -uo pipefail
WHERE=$1; SRC=$(cd "$2" && pwd)
case $WHERE in
  orchard) D=/project/community/wxu2/dopt_b1_9b; BASE=/project/community/wxu2/dopt_b1/impl ;;
  trace)   D=/trace/scratch/biosimmlab/wxu2/dopt/code/b1_9b; BASE=$SRC/impl_base ;;
  *) echo "usage: deploy_9b.sh orchard|trace <src dir>"; exit 2 ;;
esac
mkdir -p $D/scripts
log() { echo "$(date '+%F %T') [deploy_9b $WHERE] $*" | tee -a $D/DEPLOY.log; }
# md5 of the files the 9B overlay is written against (Orchard dopt_b1/impl, 12-05 01:50)
declare -A EXPECT=(
  [dopt_rl/adv.py]=8e341b68d5cf2e06cdbe0bb10e6a4023 [dopt_rl/trainer.py]=3333e7d23b7da9be3db98e698b667be6
  [dopt_rl/agent_loop.py]=605811d2d7e318e4dab6e11bc5a49616 [dopt_rl/pool.py]=da6a48037d5220f998ed6ea1a39cd029
  [dopt_rl/harness_worker.py]=b716c2fbe27cac52567b7b726c44fe0e [dopt_rl/reward.py]=4a42cedeb5d89c2c457e142bde298561
  [dopt_rl/losses.py]=b11d67b9979aae15360a0add9d990cd6 [dopt_rl/pairs.py]=f33897d09ad4b57881c77edb2820c5e1
  [configs/b1.yaml]=b1448065f1d598cffc25588669c478f4 [configs/agent_loops.yaml]=6cf02fafd9318c7b38d3a26bf7d0c866
  [scripts/b1_stage.sh]=ba4c7e6e56206307180b63fcb52383b7 [scripts/build_pool.sh]=a115e0d2df07dd7b177c0a33bb968d0f )
if [ -e $D/impl ]; then
  log "impl exists ($D/impl): left as it is"
else
  rm -rf $D/impl.tmp; mkdir -p $D/impl.tmp
  (cd $BASE && tar cf - --exclude=__pycache__ --exclude='*.pre_*' --exclude='*.pyc' .) | (cd $D/impl.tmp && tar xf -)
  bad=0
  for f in "${!EXPECT[@]}"; do
    m=$(md5sum < $D/impl.tmp/$f | cut -c1-32)
    [ "$m" = "${EXPECT[$f]}" ] || { log "MD5 MISMATCH $f: $m (expected ${EXPECT[$f]})"; bad=1; }
  done
  [ $bad -eq 0 ] || { log "ABORT: the source impl is not the one the overlay was written against"; rm -rf $D/impl.tmp; exit 3; }
  for f in dopt_rl/agent_loop.py dopt_rl/losses.py dopt_rl/trainer.py configs/b1_9b.yaml configs/agent_loops_9b.yaml \
           configs/adv_scale_seed_27b.json scripts/b1_stage_9b.sh scripts/ckpt_backup_loop.sh; do
    tr -d '\r' < $SRC/overlay/$f > $D/impl.tmp/$f
  done
  chmod +x $D/impl.tmp/scripts/*.sh
  (cd $D/impl.tmp && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
  mv $D/impl.tmp $D/impl
  log "impl installed: $BASE + 9B overlay -> $D/impl (MD5SUMS)"
fi
if [ -e $D/harness ]; then
  log "harness exists ($D/harness, COMMIT $(cat $D/harness/COMMIT 2>/dev/null)): left as it is"
else
  rm -rf $D/harness.tmp; mkdir -p $D/harness.tmp
  tar xf $SRC/harness_55159df.tar -C $D/harness.tmp && echo 55159df > $D/harness.tmp/COMMIT
  [ -f $D/harness.tmp/dopt/FORMAT_V2 ] || { log "ABORT: harness tar lacks dopt/FORMAT_V2"; rm -rf $D/harness.tmp; exit 3; }
  mv $D/harness.tmp $D/harness
  log "harness 55159df -> $D/harness ($(md5sum < $D/harness/dopt/context.py | cut -c1-8) context, $(md5sum < $D/harness/dopt/llm.py | cut -c1-8) llm, $(md5sum < $D/harness/dopt/cli.py | cut -c1-8) cli)"
fi
for f in merge_sft_adapter.py trainpool_9b_orchard.sh build_pool_9b_trace.sh deploy_9b.sh; do
  tr -d '\r' < $SRC/scripts/$f > $D/scripts/.$f.tmp && mv $D/scripts/.$f.tmp $D/scripts/$f
done
chmod +x $D/scripts/*.sh
log "scripts -> $D/scripts"

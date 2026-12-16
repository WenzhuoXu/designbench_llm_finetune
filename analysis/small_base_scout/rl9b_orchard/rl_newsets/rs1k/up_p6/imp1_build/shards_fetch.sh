#!/bin/bash
# imp1 (path stage 5): fetch the COMPLETE drc shards (a directory with a DONE marker) of
# gdrive:dopt_backup/imp1/drc_train_episodes/ into imp1_prep/drc/<shard>/ and lay their episode logs out as one run
# root imp1_prep/drc_src/<shard>__<dir of the log>/<pid>__s<seed>.jsonl (links), the layout dopt.cli._episode_files and
# node_steps.sh drcpool read. Listing and copying only (login node). A shard without DONE is never fetched or waited for.
#   shards_fetch.sh            -> prints the shards fetched and the episode count per run directory
# Then, on the chain node (srun --overlap --jobid <chain job> -n 1 -c 8 nice -n 19 bash node_steps.sh ...):
#   drcpool  imp1_prep/drc_src imp1_prep/pool_drc <T1pub train file>   improve prefixes, 12-13 result-only cut rule
#   reward   imp1_prep/pool_drc                                        restore + reward check incl. the drc pool
#   assemble imp1_prep/pool_fold imp1_prep/pool_drc                    pool with the drc improve starts folded in
#   sampler  imp1_prep/pool_fold
# and finish_pool.sh imp1_prep/pool_fold imp1_prep/pool_drc (pool_imp1 must not exist: move the earlier one aside).
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; P=$R9/imp1_prep; RC=${RCLONE:-rclone}
D=gdrive:dopt_backup/imp1/drc_train_episodes
mkdir -p $P/drc $P/drc_src
shards=$($RC lsf $D --dirs-only --contimeout 30s --timeout 120s 2>/dev/null | sed 's#/$##')
[ -n "$shards" ] || { echo "no shard directory under $D"; exit 0; }
for s in $shards; do
  if ! $RC lsf $D/$s/DONE --contimeout 30s --timeout 120s >/dev/null 2>&1; then echo "shard $s: no DONE, skipped"; continue; fi
  if [ ! -e $P/drc/$s/DONE ]; then
    rm -rf $P/drc/$s.part
    $RC copy $D/$s $P/drc/$s.part --contimeout 30s --timeout 300s >> $P/shards_fetch.log 2>&1 \
      && [ -e $P/drc/$s.part/DONE ] && $RC check $D/$s $P/drc/$s.part --one-way >> $P/shards_fetch.log 2>&1 \
      && rm -rf $P/drc/$s && mv $P/drc/$s.part $P/drc/$s || { echo "shard $s: copy failed (see shards_fetch.log)"; continue; }
  fi
  n=0
  while read -r f; do
    m=${s}__$(basename $(dirname $f)); mkdir -p $P/drc_src/$m; ln -sf $f $P/drc_src/$m/$(basename $f); n=$((n + 1))
  done < <(find $P/drc/$s -type f -name '*__s*.jsonl' | sort)
  echo "shard $s: complete, $n episode logs"
done
for m in $P/drc_src/*/; do [ -d "$m" ] && echo "$(basename $m): $(ls $m | wc -l) logs"; done

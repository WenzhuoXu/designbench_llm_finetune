#!/bin/bash
# Append prover_run links to a shard's chain: add_links.sh <shard> <last job id> <n> [cpus]
cd /project/community/wxu2/dopt_b1_9b/vm_prep
sh=$1; j=$2; n=$3; c=${4:-48}
for i in $(seq $n); do
  j=$(sbatch --parsable -c $c -t 01:00:00 --dependency=afterany:$j --export=ALL,SH=$sh,NSH=6 prover_run.sbatch) || break
  echo -n "$j "
done
echo "<- shard $sh"

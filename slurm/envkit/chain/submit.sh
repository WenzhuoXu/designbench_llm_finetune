#!/bin/bash
# Submit the chain check twice (general + preempt); the first copy to start cancels the other (same job name).
set -euo pipefail
S=$HOME/envkit/chain/orchard_chain_check.sh
bash -n $S
a=$(sbatch --parsable $S)
b=$(sbatch --parsable -p preempt --qos=preempt_qos --requeue $S)
echo "general $a preempt $b"
sleep 3; squeue -u $USER -n dopt_chain_check -o '%.8i %.10P %.8T %.20S %R'

#!/bin/bash
#SBATCH -p general
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:30:00
#SBATCH -J cap3_check
#SBATCH -o /project/community/wxu2/dopt_b1_9b/cap3_prep/logs/check_%j.out
# cap3 CPU checks of impl_cap3 (verl venv) against pool_r3h_9b, the bank and cap2's latest sampler state.
set -u
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/cap3_prep; U=$D/up1
find $U -type f \( -name "*.py" -o -name "*.sh" -o -name "*.yaml" -o -name "*.md" \) -exec sed -i 's/\r$//' {} +
md5sum $U/impl_cap3/dopt_rl/pool.py $U/cap3_check.py
sha1sum $D/bank/anchor_bank.jsonl
L=$(cat $R9/cap2/ckpt_gpg/latest_checkpointed_iteration.txt)
mkdir -p $D/check
cp $R9/cap2/adv_scale.json $D/check/cap2_adv_scale_at_step$L.json
echo "cap2 sampler state: global_step_$L"
PYTHONPATH=$U/impl_cap3 $W/envs/verl/bin/python $U/cap3_check.py --impl $U/impl_cap3 --pool $R9/pool_r3h_9b \
  --bank $D/bank/anchor_bank.jsonl --state $R9/cap2/ckpt_gpg/global_step_$L/data.pt \
  --scale $D/check/cap2_adv_scale_at_step$L.json --out $D/check
echo "$(date '+%F %T') check rc=$?"

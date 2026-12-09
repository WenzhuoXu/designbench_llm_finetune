#!/bin/bash
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -J cap3_bank
#SBATCH -o /project/community/wxu2/dopt_b1_9b/cap3_prep/logs/bank_check_%j.out
# cap3: (a) the T3|anchor bank from the anchor search (bundle python = harness workers' numerics);
#       (b) CPU checks of impl_cap3 against pool_r3h_9b, the bank and cap2's latest sampler state (verl venv).
set -u
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/cap3_prep; U=$D/up1
source $W/dopt/solvers/env.sh
[ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
OUT=$D/bank
if [ -e $OUT ]; then mv $OUT $OUT.prev.$(date +%H%M%S); fi
echo "$(date '+%F %T') host $(hostname) py $DOPT_PYTHON"
md5sum $U/build_anchor_bank.py $U/impl_cap3/dopt_rl/pool.py $R9/pool_r3h_9b/pool.jsonl
PYTHONPATH=$R9/harness:$U/impl_cap3 $DOPT_PYTHON $U/build_anchor_bank.py --search $D/anchor/search \
  --episodes $R9/pool_v1_9b/episodes --pool $R9/pool_r3h_9b/pool.jsonl --tokenizer $R9/merged_run3 --out $OUT
echo "$(date '+%F %T') bank rc=$?"
sha1sum $OUT/anchor_bank.jsonl
L=$(cat $R9/cap2/ckpt_gpg/latest_checkpointed_iteration.txt)
mkdir -p $D/check
cp $R9/cap2/adv_scale.json $D/check/cap2_adv_scale_at_step$L.json
echo "cap2 sampler state: global_step_$L"
PYTHONPATH=$U/impl_cap3 $W/envs/verl/bin/python $U/cap3_check.py --impl $U/impl_cap3 --pool $R9/pool_r3h_9b \
  --bank $OUT/anchor_bank.jsonl --state $R9/cap2/ckpt_gpg/global_step_$L/data.pt \
  --scale $D/check/cap2_adv_scale_at_step$L.json --out $D/check
echo "$(date '+%F %T') check rc=$?"

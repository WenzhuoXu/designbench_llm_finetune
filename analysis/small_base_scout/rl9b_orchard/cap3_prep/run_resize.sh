#!/bin/bash
#SBATCH -p general
#SBATCH -c 48
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -J cap3_resize
#SBATCH -o /project/community/wxu2/dopt_b1_9b/cap3_prep/logs/resize_%j.out
# cap3 reset bank, rule resize (coordinator 12-09 08:45): (a) cap3_resize.py draws + sizing + report (bundle python =
# harness workers' numerics); (b) bank2 = the old-rule resets as they are + the resize resets + native design0
# (build_anchor_bank.py --resize); (c) cap3_check.py with bank2 against cap2's latest sampler state (verl venv).
set -u
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/cap3_prep; U=$D/up2
find $U -type f \( -name "*.py" -o -name "*.sh" \) -exec sed -i 's/\r$//' {} +
source $W/dopt/solvers/env.sh
[ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
RS=$D/resize; B2=$D/bank2
for x in $RS $B2; do [ -e $x ] && mv $x $x.prev.$(date +%H%M%S); done
mkdir -p $RS
echo "$(date '+%F %T') host $(hostname) py $DOPT_PYTHON cpus ${SLURM_CPUS_PER_TASK:-?}"
md5sum $U/cap3_resize.py $U/build_anchor_bank.py $U/cap3_check.py $R9/harness/dopt/families/t3_frame/env.py \
  $R9/impl_cap3/dopt_rl/pool.py $R9/pool_r3h_9b/pool.jsonl
PYTHONPATH=$R9/harness:$U $DOPT_PYTHON $U/cap3_resize.py --search $D/anchor/search \
  --episodes $R9/pool_v1_9b/episodes --out $RS --workers ${SLURM_CPUS_PER_TASK:-8}
echo "$(date '+%F %T') resize rc=$?"
PYTHONPATH=$R9/harness:$R9/impl_cap3 $DOPT_PYTHON $U/build_anchor_bank.py --search $D/anchor/search --resize $RS \
  --episodes $R9/pool_v1_9b/episodes --pool $R9/pool_r3h_9b/pool.jsonl --tokenizer $R9/merged_run3 --out $B2
echo "$(date '+%F %T') bank2 rc=$?"
sha1sum $B2/anchor_bank.jsonl
chmod a-w $B2/anchor_bank.jsonl; chmod -R a-w $B2/episodes
L=$(cat $R9/cap2/ckpt_gpg/latest_checkpointed_iteration.txt)
mkdir -p $D/check2
cp $R9/cap2/adv_scale.json $D/check2/cap2_adv_scale_at_step$L.json
echo "cap2 sampler state: global_step_$L"
PYTHONPATH=$R9/impl_cap3 $W/envs/verl/bin/python $U/cap3_check.py --impl $R9/impl_cap3 --pool $R9/pool_r3h_9b \
  --bank $B2/anchor_bank.jsonl --state $R9/cap2/ckpt_gpg/global_step_$L/data.pt \
  --scale $D/check2/cap2_adv_scale_at_step$L.json --out $D/check2
echo "$(date '+%F %T') check rc=$?"

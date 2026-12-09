#!/bin/bash
#SBATCH -p general
#SBATCH -c 48
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -J cap3_path
#SBATCH -o /project/community/wxu2/dopt_b1_9b/cap3_prep/logs/path_%j.out
# cap3 reset bank, rule path (coordinator 12-09, after the bank2 report): (a) cap3_path.py run: stage i re-run, 3 paths
# per problem, retained-best designs recorded, selection (<= 8 per problem and band), bank2's R_MAX constraint split;
# (b) path entries (build_anchor_bank.py --only-path); (c) bank3 = bank2's lines verbatim + the path entries, episodes of
# both; (d) report; (e) cap3_check.py with bank3 against cap2's latest sampler state (verl venv).
set -u
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/cap3_prep; U=$D/up3
find $U -type f \( -name "*.py" -o -name "*.sh" \) -exec sed -i 's/\r$//' {} +
source $W/dopt/solvers/env.sh
[ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
PO=$D/path; BP=$D/bank3_part; B3=$D/bank3; B2=$D/bank2
for x in $PO $BP $B3; do [ -e $x ] && mv $x $x.prev.$(date +%H%M%S); done
mkdir -p $PO
echo "$(date '+%F %T') host $(hostname) py $DOPT_PYTHON cpus ${SLURM_CPUS_PER_TASK:-?}"
md5sum $U/cap3_path.py $U/build_anchor_bank.py $U/cap3_check.py $D/cap3_anchor.py $D/witness_v41_d0684e2.py \
  $R9/harness/dopt/families/t3_frame/env.py $R9/impl_cap3/dopt_rl/pool.py $B2/anchor_bank.jsonl
PYTHONPATH=$R9/harness:$U:$D $DOPT_PYTHON $U/cap3_path.py run --search $D/anchor/search \
  --episodes $R9/pool_v1_9b/episodes --resize $D/resize --out $PO --workers ${SLURM_CPUS_PER_TASK:-8} || exit 3
echo "$(date '+%F %T') path run done"
PYTHONPATH=$R9/harness:$R9/impl_cap3 $DOPT_PYTHON $U/build_anchor_bank.py --search $D/anchor/search --only-path \
  --path-select $PO/selected.json --episodes $R9/pool_v1_9b/episodes --pool $R9/pool_r3h_9b/pool.jsonl \
  --tokenizer $R9/merged_run3 --out $BP || exit 3
echo "$(date '+%F %T') path entries built: $(wc -l < $BP/anchor_bank.jsonl)"
mkdir -p $B3/episodes
cp -p $B2/episodes/* $B3/episodes/
N2=$(ls $B2/episodes | wc -l); NP=$(ls $BP/episodes | wc -l)
cp -n -p $BP/episodes/* $B3/episodes/
N3=$(ls $B3/episodes | wc -l)
[ "$N3" -eq $((N2 + NP)) ] || { echo "episode file names collide: $N2 + $NP != $N3"; exit 3; }
cat $B2/anchor_bank.jsonl $BP/anchor_bank.jsonl > $B3/anchor_bank.jsonl.tmp && mv $B3/anchor_bank.jsonl.tmp $B3/anchor_bank.jsonl
cmp <(head -n $(wc -l < $B2/anchor_bank.jsonl) $B3/anchor_bank.jsonl) $B2/anchor_bank.jsonl && echo "bank3 starts with bank2's lines verbatim"
cp $BP/BANK_REPORT.json $B3/BANK_REPORT_path.json; cp $B2/BANK_REPORT.json $B3/BANK_REPORT_bank2.json
PYTHONPATH=$R9/harness:$U:$D $DOPT_PYTHON $U/cap3_path.py report --out $PO --bank $B3/anchor_bank.jsonl
echo "$(date '+%F %T') report rc=$?"
sha1sum $B3/anchor_bank.jsonl
chmod a-w $B3/anchor_bank.jsonl; chmod -R a-w $B3/episodes
L=$(cat $R9/cap2/ckpt_gpg/latest_checkpointed_iteration.txt)
mkdir -p $D/check3
cp $R9/cap2/adv_scale.json $D/check3/cap2_adv_scale_at_step$L.json
echo "cap2 sampler state: global_step_$L"
PYTHONPATH=$R9/impl_cap3 $W/envs/verl/bin/python $U/cap3_check.py --impl $R9/impl_cap3 --pool $R9/pool_r3h_9b \
  --bank $B3/anchor_bank.jsonl --state $R9/cap2/ckpt_gpg/global_step_$L/data.pt \
  --scale $D/check3/cap2_adv_scale_at_step$L.json --out $D/check3
echo "$(date '+%F %T') check rc=$?"

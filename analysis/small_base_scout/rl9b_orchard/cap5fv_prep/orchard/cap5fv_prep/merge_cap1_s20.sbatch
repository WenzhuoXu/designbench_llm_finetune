#!/bin/bash
#SBATCH -p preempt
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH --requeue
#SBATCH -J cap5fv_merge
#SBATCH -o /project/community/wxu2/dopt_b1_9b/cap5fv_prep/merge_cap1_s20_%j.log
# Stage 66 cap5fv start model (coordinator 12-11 phase 1 item 6; attack A9): merged cap1 step 20 = merged_run3 + cap1's step-20
# LoRA, built on CPU with the measurement's own tools (rl9beval src: convert_verl_lora.py, merge_sft_adapter.py), as the drc
# measurement of cap1 step 20 did (drc adapters/cap1_step20, sha1 227d570b). Checks: the six actor files' md5 = drc's
# expected/ckpt_cap20.md5; merged_run3 = drc's sha1s; adapter sha1 = drc's; 248 modules. Idempotent (a requeue redoes only
# what is missing). Writes $OUT (MERGE.json last) and $OUT.SHA1SUMS. cap1's files are only read.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; EV=$R9/rl9beval_orch/drc/rl9beval; P=$R9/cap5fv_prep
A=$R9/cap1/ckpt_gpg/global_step_20/actor; R3M=$R9/merged_run3
AD=$P/adapters/cap1_step20; OUT=$R9/merged_cap1_s20
PY=$WO/envs/kshot/bin/python
WANT_ASHA=227d570bfe9154dc38fa53c1e6dc78c1550536a3
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 TMPDIR=/tmp/cap5fv_merge_${SLURM_JOB_ID:-$$}
mkdir -p $TMPDIR $P/adapters
log() { echo "$(date '+%F %T') [cap5fv merge] $*"; }
FILES="model_world_size_4_rank_0.pt model_world_size_4_rank_1.pt model_world_size_4_rank_2.pt model_world_size_4_rank_3.pt lora_train_meta.json fsdp_config.json"
(cd $A && md5sum -c --quiet $P/ckpt_cap20.drc.md5) || { log "ABORT: $A differs from drc's ckpt_cap20.md5"; exit 3; }
log "cap1 step-20 actor files = drc's md5s"
(cd $R3M && sha1sum -c --quiet $EV/expected/merged_run3.SHA1SUMS) || { log "ABORT: merged_run3 differs from drc's sha1s"; exit 4; }
log "merged_run3 = drc's"
if [ ! -s $AD/adapter_model.safetensors ]; then
  $PY -I $EV/src/convert_verl_lora.py $A $AD --base $R3M 2>&1 | grep -v DeviceMesh | tail -1 > $P/convert_cap20.log
fi
log "$(tail -1 $P/convert_cap20.log)"
grep -q "sha1 $WANT_ASHA" $P/convert_cap20.log || { log "ABORT: adapter sha1 is not drc's $WANT_ASHA"; exit 3; }
if [ ! -s $OUT/MERGE.json ]; then
  rm -rf $OUT
  $PY -I $EV/src/merge_sft_adapter.py --base $R3M --adapter $AD --out $OUT --expect-modules 248 --dry-run > $P/mapcheck_cap20.log 2>&1 \
    || { log "ABORT: key map failed ($P/mapcheck_cap20.log)"; exit 4; }
  $PY -I $EV/src/merge_sft_adapter.py --base $R3M --adapter $AD --out $OUT --expect-modules 248 > $P/merge_cap20.log 2>&1 \
    || { log "ABORT: merge failed ($P/merge_cap20.log)"; exit 4; }
fi
[ -s $OUT/MERGE.json ] || { log "ABORT: $OUT/MERGE.json missing"; exit 4; }
log "$(tail -1 $P/merge_cap20.log)"
(cd $OUT && sha1sum $(ls | sort)) > $OUT.SHA1SUMS.tmp && mv $OUT.SHA1SUMS.tmp $OUT.SHA1SUMS
log "DONE: $OUT ($(du -sh $OUT | cut -f1)), $OUT.SHA1SUMS $(wc -l < $OUT.SHA1SUMS) files"
rm -rf $TMPDIR

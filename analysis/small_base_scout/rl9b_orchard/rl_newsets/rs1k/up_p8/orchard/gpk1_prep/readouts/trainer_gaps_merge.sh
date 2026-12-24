#!/bin/bash
# Readout 1 of TRAINER_GAPS_READOUT.md: stored adapters (gpk1g steps 1, 6, 12 from Drive), CPU only.
R9=/project/community/wxu2/dopt_b1_9b; O=$R9/mpr1_build/gaps; T=/tmp/gaps; mkdir -p $O $T; cd $O
export OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1; unset PYTHONPATH
PY=/project/community/wxu2/envs/verl/bin/python
G="$PY $O/trainer_gaps_merge.py"
$G fcr1_17 $R9/merged_pkb1g18 $R9/fcr1_eval/adapter_step17 $O/fcr1_17.json $R9/merged_fcr1g17 > $O/fcr1_17.log 2>&1 &
$G pkb1_18 $R9/merged_imp1g17 $R9/pkb1_eval/adapter_step18 $O/pkb1_18.json $R9/merged_pkb1g18 > $O/pkb1_18.log 2>&1 &
$G gpk1g_28 $R9/merged_fcr1g17 $R9/gpk1g_eval/adapter_step28 $O/gpk1g_28.json > $O/gpk1g_28.log 2>&1 &
for n in 1 6 12; do
  A=$T/step$n/actor; mkdir -p $A
  rclone copy gdrive:dopt_backup/orchard/project/dopt_b1_9b/gpk1g/ckpt_gpk/global_step_$n/actor $A --include "model_world_size_4_rank_*.pt" --include "lora_train_meta.json" --include "fsdp_config.json" --include "huggingface/config.json" --drive-chunk-size 128M --transfers 4 > $O/fetch_$n.log 2>&1 \
    && $PY -I $R9/rl9beval_orch/drc/rl9beval/src/convert_verl_lora.py $A $T/ad$n --base $R9/merged_fcr1g17 > $O/conv_$n.log 2>&1 \
    && $G gpk1g_$n $R9/merged_fcr1g17 $T/ad$n $O/gpk1g_$n.json > $O/gpk1g_$n.log 2>&1
done
wait; echo done > $O/END

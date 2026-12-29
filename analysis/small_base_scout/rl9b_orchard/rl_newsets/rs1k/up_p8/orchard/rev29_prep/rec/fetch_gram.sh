#!/bin/bash
# stored checkpoints' adapter weights from Drive (no optimizer files), then the Gram matrices
O=/project/community/wxu2/dopt_b1_9b/rev29_prep/rec; B=gdrive:dopt_backup/orchard/project/dopt_b1_9b
RC=${RCLONE:-$(command -v rclone || echo $HOME/bin/rclone)}
get() { st=$1; ck=$2; shift 2; for s in "$@"; do
  d=$O/ckpt/$st/s$s; mkdir -p $d
  $RC copy $B/$st/$ck/global_step_$s/actor $d --include 'model_world_size_4_rank_*.pt' --include 'lora_train_meta.json' --contimeout 20s --timeout 300s --retries 5 --transfers 4 --drive-chunk-size 128M && echo "$st $s $(ls $d | wc -l)"; done; }
P=/project/community/wxu2/envs/kshot/bin/python
get rs1k2 ckpt_gpg 4 8 12
get pkb1 ckpt_gpg 4 8 12 16
get fcr1 ckpt_gpg 4 8 12
get tlc17b ckpt_tlc 4 8 12 16 28 56 84
get mpr1 ckpt_mpr 4 8 12 16 18 36 54
get t4d1p ckpt_gpg 4 8 12 16 18 27
get t4d1c ckpt_gpg 4 8 12 16 28
export PYTHONNOUSERSITE=1 NT=6
for s in rs1k2 pkb1 fcr1 tlc17b mpr1 t4d1p t4d1c; do nice -n 5 $P $O/gram.py $O/gram.json $s; done
echo GRAM_DONE
